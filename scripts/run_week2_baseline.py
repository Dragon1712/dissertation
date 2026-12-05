"""Run the week-two mixed-variable NSGA-II baseline 30 times."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shipopt import (
    EnsembleVoyageEvaluator,
    NSGA2,
    NSGA2Config,
    VesselModel,
    RouteSpeedProblem,
    make_controlled_ensemble,
)
from shipopt.metrics import hypervolume, igd_plus, nondominated_mask


REFERENCE_POINT = np.array([1000.0, 100.0, 1200.0])


def build_problem() -> RouteSpeedProblem:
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


def summarize(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "std": float(np.std(array, ddof=1)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
    }


def main() -> None:
    runs = []
    fronts = []
    for run_index in range(30):
        problem = build_problem()
        optimizer = NSGA2(
            problem,
            NSGA2Config(
                population_size=40,
                generations=20,
                crossover_probability=0.90,
                speed_mutation_std=0.8,
                seed=1000 + run_index,
                reference_point=tuple(REFERENCE_POINT),
            ),
        )
        result = optimizer.run()
        front_points = np.array([individual.objectives for individual in result.front])
        fronts.append(front_points)
        runs.append(
            {
                "run": run_index + 1,
                "seed": 1000 + run_index,
                "evaluation_count": result.evaluation_count,
                "final_population_size": len(result.population),
                "final_front_size": len(result.front),
                "feasible_rate": float(
                    sum(individual.feasible for individual in result.population)
                    / len(result.population)
                ),
                "history": list(result.history),
            }
        )

    combined = np.vstack(fronts)
    reference_front = combined[nondominated_mask(combined)]
    hv_values = []
    igd_values = []
    for run, front in zip(runs, fronts):
        run_hv = hypervolume(front, REFERENCE_POINT)
        run_igd = igd_plus(front, reference_front)
        run["final_hypervolume"] = run_hv
        run["final_igd_plus"] = run_igd
        hv_values.append(run_hv)
        igd_values.append(run_igd)

    report = {
        "experiment": "week2_mixed_variable_nsga2_baseline",
        "data_type": "controlled_synthetic_weather_ensemble",
        "scenario_count": 20,
        "population_size": 40,
        "generations": 20,
        "independent_runs": 30,
        "reference_point": REFERENCE_POINT.tolist(),
        "approximate_reference_front_size": int(len(reference_front)),
        "summary": {
            "hypervolume": summarize(hv_values),
            "igd_plus": summarize(igd_values),
            "feasible_rate": summarize([run["feasible_rate"] for run in runs]),
            "evaluation_count": summarize([run["evaluation_count"] for run in runs]),
        },
        "runs": runs,
    }
    output = ROOT / "results" / "week2_nsga2_baseline.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(f"approximate_reference_front_size={len(reference_front)}")
    print(f"report={output}")


if __name__ == "__main__":
    main()
