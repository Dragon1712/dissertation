"""Run the decision-distance composition ablation under a matched budget."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_week6_weather_distance import (  # noqa: E402
    REFERENCE_POINT,
    apply_mixed_weather_shift,
    apply_weather_shift,
    build_problem,
    build_problem_from_fields,
    route_time_profile,
)
from shipopt import (  # noqa: E402
    NSGA2,
    NSGA2Config,
    decision_related_weather_distance,
)
from shipopt.metrics import hypervolume, igd_plus, nondominated_mask  # noqa: E402


VARIANTS = ("weather_only", "weather_plus_objective", "weather_plus_risk")
TARGET_COUNT = 20
POPULATION_SIZE = 24
GENERATIONS = 10


def ci_summary(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    mean = float(np.mean(array))
    margin = 1.96 * float(np.std(array, ddof=1)) / np.sqrt(len(array)) if len(array) > 1 else 0.0
    return {"mean": mean, "std": float(np.std(array, ddof=1)), "ci95_low": mean - margin, "ci95_high": mean + margin}


def main() -> None:
    rows = []
    for target_index in range(1, TARGET_COUNT + 1):
        target_problem, target_fields = build_problem(10000 + target_index, 0.5)
        target_fields = apply_mixed_weather_shift(
            target_fields, 0.45 + 0.04 * target_index, 1.6 - 0.03 * target_index
        )
        target_problem = build_problem_from_fields(target_problem.evaluator.grid, target_fields)
        sources = []
        for source_index, mode in enumerate(("route", "off_route", "route", "off_route")):
            source_problem, source_fields = build_problem(10000 + target_index, 0.3 + 0.2 * source_index)
            source_fields = apply_weather_shift(source_fields, mode, 0.5 + 0.2 * source_index)
            source_problem = build_problem_from_fields(source_problem.evaluator.grid, source_fields)
            source_result = NSGA2(
                source_problem,
                NSGA2Config(population_size=POPULATION_SIZE, generations=GENERATIONS, seed=11000 + target_index * 10 + source_index, reference_point=tuple(REFERENCE_POINT)),
            ).run()
            weather_values = []
            objective_values = []
            risk_values = []
            for individual in source_result.population:
                route, times, weights = route_time_profile(source_problem, individual)
                weather_values.append(decision_related_weather_distance(source_fields, target_fields, route, times, weights))
                target_individual = target_problem.evaluate(individual.clone())
                source_objective = np.asarray(individual.objectives, dtype=float)
                target_objective = np.asarray(target_individual.objectives, dtype=float)
                objective_values.append(float(np.linalg.norm((target_objective - source_objective) / REFERENCE_POINT)))
                risk_values.append(float(abs(target_objective[2] - source_objective[2]) / REFERENCE_POINT[2]))
            sources.append({
                "population": source_result.population,
                "weather": float(np.mean(weather_values)),
                "objective": float(np.mean(objective_values)),
                "risk": float(np.mean(risk_values)),
            })
        config = NSGA2Config(population_size=POPULATION_SIZE, generations=GENERATIONS, seed=12000 + target_index, reference_point=tuple(REFERENCE_POINT))
        cold = NSGA2(target_problem, config).run()
        results = {"cold_start": cold}
        for variant in VARIANTS:
            scores = {
                source_index: (
                    source["weather"]
                    if variant == "weather_only"
                    else 0.25 * source["weather"] + 2.0 * source["objective"]
                    if variant == "weather_plus_objective"
                    else 0.25 * source["weather"] + 5.0 * source["risk"]
                )
                for source_index, source in enumerate(sources)
            }
            selected = min(scores, key=scores.get)
            results[variant] = NSGA2(target_problem, config).run(initial_population=sources[selected]["population"])
            rows.append({"target_index": target_index, "variant": variant, "selected_source": selected, "result": results[variant]})
        all_points = np.vstack([np.asarray([item.objectives for item in result.front], dtype=float) for result in results.values()])
        reference_front = all_points[nondominated_mask(all_points)]
        cold_front = np.asarray([item.objectives for item in cold.front], dtype=float)
        cold_hv = hypervolume(cold_front, REFERENCE_POINT)
        cold_igd = igd_plus(cold_front, reference_front)
        for row in [item for item in rows if item["target_index"] == target_index]:
            front = np.asarray([item.objectives for item in row["result"].front], dtype=float)
            row["hypervolume_gain"] = float(hypervolume(front, REFERENCE_POINT) - cold_hv)
            row["igd_plus_improvement"] = float(cold_igd - igd_plus(front, reference_front))
            row["negative_migration"] = bool(row["hypervolume_gain"] < 0.0 or row["igd_plus_improvement"] < 0.0)
            row["evaluation_count"] = row["result"].evaluation_count
            del row["result"]
    summary = {}
    for variant in VARIANTS:
        selected = [row for row in rows if row["variant"] == variant]
        summary[variant] = {
            "hypervolume_gain": ci_summary([row["hypervolume_gain"] for row in selected]),
            "igd_plus_improvement": ci_summary([row["igd_plus_improvement"] for row in selected]),
            "negative_migration_rate": float(np.mean([row["negative_migration"] for row in selected])),
            "evaluation_count": sorted({row["evaluation_count"] for row in selected}),
        }
    report = {
        "experiment": "week7_decision_distance_composition_ablation",
        "data_type": "controlled_synthetic_weather_ensemble",
        "variants": list(VARIANTS),
        "target_count": TARGET_COUNT,
        "population_size": POPULATION_SIZE,
        "generations": GENERATIONS,
        "same_evaluation_budget": True,
        "evaluation_count_per_run": POPULATION_SIZE * (GENERATIONS + 1),
        "summary": summary,
        "runs": rows,
    }
    output = ROOT / "results" / "week7_decision_distance_ablation.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary, "report": str(output)}, indent=2))


if __name__ == "__main__":
    main()
