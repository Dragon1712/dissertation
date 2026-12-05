"""Compare route-only, speed-only, and joint route-speed searches."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from math import comb
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shipopt import (
    EnsembleVoyageEvaluator,
    FixedRouteProblem,
    FixedSpeedProblem,
    NSGA2,
    NSGA2Config,
    RouteSpeedProblem,
    VesselModel,
    make_controlled_ensemble,
)
from shipopt.metrics import hypervolume, igd_plus, nondominated_mask


METHODS = (
    "fixed_speed_route_search",
    "fixed_route_speed_search",
    "joint_route_speed_search",
)
REFERENCE_POINT = np.array([1000.0, 100.0, 1200.0])


def build_base_problem() -> RouteSpeedProblem:
    grid, weather_fields = make_controlled_ensemble(
        scenario_count=20, nx=41, ny=31, time_count=5, seed=7
    )
    evaluator = EnsembleVoyageEvaluator(
        grid=grid,
        weather_fields=weather_fields,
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
        arrival_window=(0.0, 100.0),
    )


def build_problem(method: str) -> RouteSpeedProblem:
    base = build_base_problem()
    if method == "fixed_speed_route_search":
        return FixedSpeedProblem(base, fixed_speeds=np.full(4, 15.0))
    if method == "fixed_route_speed_search":
        return FixedRouteProblem(base, fixed_route_genes=(1, 1, 1))
    if method == "joint_route_speed_search":
        return base
    raise ValueError(f"unknown method {method}")


def run_one(payload: tuple[str, int, int, int, int]) -> dict:
    method, run_index, population_size, generations, seed = payload
    problem = build_problem(method)
    optimizer = NSGA2(
        problem,
        NSGA2Config(
            population_size=population_size,
            generations=generations,
            crossover_probability=0.90,
            mutation_probability=1.0 / 7.0,
            speed_mutation_std=0.8,
            seed=seed,
            reference_point=tuple(REFERENCE_POINT),
        ),
    )
    result = optimizer.run()
    return {
        "method": method,
        "run": run_index,
        "seed": seed,
        "evaluation_count": result.evaluation_count,
        "population_size": len(result.population),
        "front_size": len(result.front),
        "feasible_rate": float(
            sum(individual.feasible for individual in result.population)
            / len(result.population)
        ),
        "front_objectives": [list(individual.objectives) for individual in result.front],
        "history": list(result.history),
    }


def summarize(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "std": float(np.std(array, ddof=1)) if len(array) > 1 else 0.0,
        "min": float(np.min(array)),
        "max": float(np.max(array)),
    }


def sign_test_p_value(differences: np.ndarray) -> float:
    nonzero = differences[np.abs(differences) > 1e-12]
    if len(nonzero) == 0:
        return 1.0
    wins = int(np.sum(nonzero > 0))
    failures = len(nonzero) - wins
    lower_tail = min(wins, failures)
    probability = sum(
        comb(len(nonzero), index) * 0.5 ** len(nonzero)
        for index in range(lower_tail + 1)
    )
    return float(min(1.0, 2.0 * probability))


def pairwise_comparison(
    rows: list[dict], metric: str, other_method: str, higher_is_better: bool
) -> dict[str, float | int]:
    joint = {
        row["seed"]: row[metric]
        for row in rows
        if row["method"] == "joint_route_speed_search"
    }
    other = {row["seed"]: row[metric] for row in rows if row["method"] == other_method}
    differences = np.array([joint[seed] - other[seed] for seed in sorted(joint)], dtype=float)
    if not higher_is_better:
        differences = -differences
    return {
        "metric": metric,
        "joint_method": "joint_route_speed_search",
        "other_method": other_method,
        "runs": int(len(differences)),
        "joint_better_count": int(np.sum(differences > 1e-12)),
        "tie_count": int(np.sum(np.abs(differences) <= 1e-12)),
        "joint_better_rate": float(np.mean(differences > 1e-12)),
        "mean_difference": float(np.mean(differences)),
        "median_difference": float(np.median(differences)),
        "sign_test_p_value": sign_test_p_value(differences),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--population-size", type=int, default=40)
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--workers", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.runs < 1 or args.population_size < 2 or args.generations < 1:
        raise ValueError("runs, population-size, and generations must be positive")
    tasks = [
        (method, run_index, args.population_size, args.generations, 2000 + run_index)
        for run_index in range(1, args.runs + 1)
        for method in METHODS
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        rows = list(executor.map(run_one, tasks))
    rows.sort(key=lambda row: (row["method"], row["run"]))

    all_points = np.vstack(
        [np.asarray(row["front_objectives"], dtype=float) for row in rows]
    )
    reference_front = all_points[nondominated_mask(all_points)]
    for row in rows:
        points = np.asarray(row["front_objectives"], dtype=float)
        row["final_hypervolume"] = hypervolume(points, REFERENCE_POINT)
        row["final_igd_plus"] = igd_plus(points, reference_front)
        del row["front_objectives"]

    summary = {}
    for method in METHODS:
        method_rows = [row for row in rows if row["method"] == method]
        summary[method] = {
            "hypervolume": summarize([row["final_hypervolume"] for row in method_rows]),
            "igd_plus": summarize([row["final_igd_plus"] for row in method_rows]),
            "feasible_rate": summarize([row["feasible_rate"] for row in method_rows]),
            "evaluation_count": summarize([row["evaluation_count"] for row in method_rows]),
        }

    pairwise = []
    for other_method in METHODS[:2]:
        pairwise.append(pairwise_comparison(rows, "final_hypervolume", other_method, True))
        pairwise.append(pairwise_comparison(rows, "final_igd_plus", other_method, False))

    report = {
        "experiment": "week3_route_speed_coupling",
        "data_type": "controlled_synthetic_weather_ensemble",
        "methods": list(METHODS),
        "scenario_count": 20,
        "population_size": args.population_size,
        "generations": args.generations,
        "independent_runs_per_method": args.runs,
        "same_evaluation_budget": True,
        "reference_point": REFERENCE_POINT.tolist(),
        "approximate_reference_front_size": int(len(reference_front)),
        "summary": summary,
        "pairwise_comparisons": pairwise,
        "runs": rows,
    }
    output = ROOT / "results" / "week3_coupling_experiment.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary, "pairwise_comparisons": pairwise}, indent=2))
    print(f"approximate_reference_front_size={len(reference_front)}")
    print(f"report={output}")


if __name__ == "__main__":
    main()
