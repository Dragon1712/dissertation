"""Run the week-four independent versus cooperative search pre-experiment."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from math import comb
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shipopt import (
    CooperativeRouteSpeedProblem,
    EnsembleVoyageEvaluator,
    NSGA2,
    NSGA2Config,
    RouteSpeedProblem,
    VesselModel,
    make_controlled_ensemble,
)
from shipopt.metrics import hypervolume, igd_plus, nondominated_mask


COUPLING_LEVELS = {"weak": 0.0, "medium": 1.0, "strong": 2.0}
METHODS = ("independent", "cooperative")
REFERENCE_POINT = np.array([1000.0, 100.0, 1200.0])


def build_base_problem(temporal_variability: float) -> RouteSpeedProblem:
    grid, weather_fields = make_controlled_ensemble(
        scenario_count=20,
        nx=41,
        ny=31,
        time_count=5,
        seed=7,
        temporal_variability=temporal_variability,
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


def run_one(payload: tuple[str, str, int, int, int, int]) -> dict:
    level, method, run_index, population_size, generations, seed = payload
    base = build_base_problem(COUPLING_LEVELS[level])
    problem = (
        base
        if method == "independent"
        else CooperativeRouteSpeedProblem(base)
    )
    start = time.perf_counter()
    result = NSGA2(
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
    ).run()
    elapsed = time.perf_counter() - start
    return {
        "coupling_level": level,
        "method": method,
        "run": run_index,
        "seed": seed,
        "evaluation_count": result.evaluation_count,
        "feasible_rate": float(
            sum(individual.feasible for individual in result.population)
            / len(result.population)
        ),
        "elapsed_seconds": float(elapsed),
        "front_size": len(result.front),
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


def pairwise(rows: list[dict], level: str, metric: str, higher_is_better: bool) -> dict:
    cooperative = {
        row["seed"]: row[metric]
        for row in rows
        if row["coupling_level"] == level and row["method"] == "cooperative"
    }
    independent = {
        row["seed"]: row[metric]
        for row in rows
        if row["coupling_level"] == level and row["method"] == "independent"
    }
    differences = np.array(
        [cooperative[seed] - independent[seed] for seed in sorted(cooperative)],
        dtype=float,
    )
    if not higher_is_better:
        differences = -differences
    return {
        "coupling_level": level,
        "metric": metric,
        "cooperative_better_count": int(np.sum(differences > 1e-12)),
        "tie_count": int(np.sum(np.abs(differences) <= 1e-12)),
        "cooperative_better_rate": float(np.mean(differences > 1e-12)),
        "mean_difference": float(np.mean(differences)),
        "median_difference": float(np.median(differences)),
        "sign_test_p_value": sign_test_p_value(differences),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--population-size", type=int, default=40)
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--workers", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tasks = [
        (
            level,
            method,
            run_index,
            args.population_size,
            args.generations,
            4000 + level_index * 100 + run_index,
        )
        for level_index, level in enumerate(COUPLING_LEVELS)
        for run_index in range(1, args.runs + 1)
        for method in METHODS
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        rows = list(executor.map(run_one, tasks))
    rows.sort(key=lambda row: (row["coupling_level"], row["method"], row["run"]))

    summary = {}
    pairwise_comparisons = []
    for level in COUPLING_LEVELS:
        level_rows = [row for row in rows if row["coupling_level"] == level]
        points = np.vstack(
            [np.asarray(row["front_objectives"], dtype=float) for row in level_rows]
        )
        reference_front = points[nondominated_mask(points)]
        for row in level_rows:
            front = np.asarray(row["front_objectives"], dtype=float)
            row["final_hypervolume"] = hypervolume(front, REFERENCE_POINT)
            row["final_igd_plus"] = igd_plus(front, reference_front)
            del row["front_objectives"]
        summary[level] = {}
        for method in METHODS:
            method_rows = [
                row for row in level_rows if row["method"] == method
            ]
            summary[level][method] = {
                "hypervolume": summarize(
                    [row["final_hypervolume"] for row in method_rows]
                ),
                "igd_plus": summarize(
                    [row["final_igd_plus"] for row in method_rows]
                ),
                "feasible_rate": summarize(
                    [row["feasible_rate"] for row in method_rows]
                ),
                "evaluation_count": summarize(
                    [row["evaluation_count"] for row in method_rows]
                ),
                "elapsed_seconds": summarize(
                    [row["elapsed_seconds"] for row in method_rows]
                ),
            }
        pairwise_comparisons.extend(
            [
                pairwise(level_rows, level, "final_hypervolume", True),
                pairwise(level_rows, level, "final_igd_plus", False),
            ]
        )

    report = {
        "experiment": "week4_independent_vs_cooperative_search",
        "data_type": "controlled_synthetic_weather_ensemble",
        "coupling_levels": COUPLING_LEVELS,
        "methods": list(METHODS),
        "population_size": args.population_size,
        "generations": args.generations,
        "independent_runs_per_cell": args.runs,
        "same_evaluation_budget": True,
        "reference_point": REFERENCE_POINT.tolist(),
        "summary": summary,
        "pairwise_comparisons": pairwise_comparisons,
        "runs": rows,
    }
    output = ROOT / "results" / "week4_cooperation_preexperiment.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary, "pairwise_comparisons": pairwise_comparisons}, indent=2))
    print(f"report={output}")


if __name__ == "__main__":
    main()
