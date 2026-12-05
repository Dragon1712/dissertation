"""Validate migration strategies under a matched evaluation budget."""

from __future__ import annotations

from dataclasses import asdict
import json
from math import comb
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_week6_weather_distance import (  # noqa: E402
    REFERENCE_POINT,
    apply_weather_shift,
    apply_mixed_weather_shift,
    build_problem,
    build_problem_from_fields,
    route_time_profile,
)
from shipopt import (  # noqa: E402
    NSGA2,
    NSGA2Config,
    check_weather_data_feasibility,
    decision_related_weather_distance,
    global_weather_distance,
)
from shipopt.metrics import hypervolume, igd_plus, nondominated_mask  # noqa: E402


STRATEGIES = (
    "cold_start",
    "random_migration",
    "direct_inheritance",
    "global_distance_transfer",
    "decision_distance_transfer",
)
POPULATION_SIZE = 24
GENERATIONS = 10
TARGET_COUNT = 20


def sign_test_p_value(differences: np.ndarray) -> float:
    nonzero = differences[np.abs(differences) > 1e-12]
    if len(nonzero) == 0:
        return 1.0
    wins = int(np.sum(nonzero > 0.0))
    losses = len(nonzero) - wins
    tail = min(wins, losses)
    probability = sum(
        comb(len(nonzero), index) * 0.5 ** len(nonzero)
        for index in range(tail + 1)
    )
    return float(min(1.0, 2.0 * probability))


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


def build_config(seed: int) -> NSGA2Config:
    return NSGA2Config(
        population_size=POPULATION_SIZE,
        generations=GENERATIONS,
        crossover_probability=0.90,
        mutation_probability=1.0 / 7.0,
        speed_mutation_std=0.8,
        seed=seed,
        reference_point=tuple(REFERENCE_POINT),
    )


def source_decision_distance(source_problem, source_fields, target_fields, population) -> float:
    distances = []
    for individual in population:
        route, sample_times, weights = route_time_profile(source_problem, individual)
        distances.append(
            decision_related_weather_distance(
                source_fields,
                target_fields,
                route,
                sample_times,
                weights,
            )
        )
    return float(np.mean(distances))


def select_source(strategy: str, sources: list[dict], target_fields, rng: np.random.Generator) -> int | None:
    if strategy == "cold_start":
        return None
    if strategy == "random_migration":
        return int(rng.integers(0, len(sources)))
    if strategy == "direct_inheritance":
        return 0
    if strategy == "global_distance_transfer":
        distances = [global_weather_distance(item["fields"], target_fields) for item in sources]
        return int(np.argmin(distances))
    if strategy == "decision_distance_transfer":
        distances = [item["decision_distance"] for item in sources]
        return int(np.argmin(distances))
    raise ValueError(f"unknown strategy {strategy}")


def first_recovery_evaluations(history, threshold: float) -> int | None:
    for record in history:
        if record["hypervolume"] >= threshold:
            return int(record["evaluations"])
    return None


def run_target(target_index: int) -> tuple[list[dict], dict]:
    target_seed = 9000 + target_index
    target_variability = 0.50
    target_problem, target_fields = build_problem(target_seed, target_variability)
    target_fields = apply_mixed_weather_shift(
        target_fields,
        route_amplitude=0.45 + 0.05 * target_index,
        off_route_amplitude=1.60 - 0.04 * target_index,
    )
    constraint_levels = {
        "normal": (0.0, 100.0),
        "tight": (0.0, 25.0),
        "extreme": (0.0, 20.0),
    }
    constraint_level = ("normal", "tight", "extreme")[(target_index - 1) % 3]
    target_problem = build_problem_from_fields(
        target_problem.evaluator.grid,
        target_fields,
        constraint_levels[constraint_level],
    )
    source_variabilities = (0.25, 0.50, 0.75, 1.00)
    sources = []
    for source_index, source_variability in enumerate(source_variabilities):
        source_problem, source_fields = build_problem(target_seed, source_variability)
        source_fields = apply_weather_shift(
            source_fields,
            ("route", "off_route", "route", "off_route")[source_index],
            (0.55, 0.55, 1.10, 1.10)[source_index],
        )
        source_problem = build_problem_from_fields(
            source_problem.evaluator.grid,
            source_fields,
            constraint_levels[constraint_level],
        )
        source_result = NSGA2(
            source_problem,
            build_config(9100 + target_index * 10 + source_index),
        ).run()
        sources.append(
            {
                "source_index": source_index,
                "problem": source_problem,
                "fields": source_fields,
                "population": source_result.population,
                "global_distance": global_weather_distance(source_fields, target_fields),
                "decision_distance": source_decision_distance(
                    source_problem, source_fields, target_fields, source_result.population
                ),
            }
        )

    raw_results = []
    rng = np.random.default_rng(9500 + target_index)
    for strategy_index, strategy in enumerate(STRATEGIES):
        selected_source = select_source(strategy, sources, target_fields, rng)
        initial_population = (
            None
            if selected_source is None
            else sources[selected_source]["population"]
        )
        result = NSGA2(
            target_problem,
            build_config(9600 + target_index),
        ).run(initial_population=initial_population)
        raw_results.append(
            {
                "target_index": target_index,
                "constraint_level": constraint_level,
                "strategy": strategy,
                "selected_source_index": selected_source,
                "source_global_distance": (
                    None
                    if selected_source is None
                    else sources[selected_source]["global_distance"]
                ),
                "source_decision_distance": (
                    None
                    if selected_source is None
                    else sources[selected_source]["decision_distance"]
                ),
                "result": result,
                "evaluation_count": result.evaluation_count,
                "feasible_rate": float(
                    np.mean([item.feasible for item in result.population])
                ),
            }
        )

    all_points = np.vstack(
        [
            np.asarray([item.objectives for item in row["result"].front], dtype=float)
            for row in raw_results
        ]
    )
    reference_front = all_points[nondominated_mask(all_points)]
    for row in raw_results:
        front = np.asarray(
            [item.objectives for item in row["result"].front], dtype=float
        )
        row["hypervolume"] = float(hypervolume(front, REFERENCE_POINT))
        row["igd_plus"] = float(igd_plus(front, reference_front))
        row["history"] = list(row["result"].history)
        del row["result"]
    cold = next(row for row in raw_results if row["strategy"] == "cold_start")
    for row in raw_results:
        row["hypervolume_gain"] = float(row["hypervolume"] - cold["hypervolume"])
        row["igd_plus_improvement"] = float(cold["igd_plus"] - row["igd_plus"])
        row["negative_migration"] = bool(
            row["strategy"] != "cold_start"
            and (
                row["hypervolume_gain"] < 0.0
                or row["igd_plus_improvement"] < 0.0
            )
        )
        row["recovery_evaluations"] = (
            0
            if row["strategy"] == "cold_start"
            else first_recovery_evaluations(row["history"], cold["hypervolume"])
        )
        del row["history"]
    feasibility = {
        "target": asdict(
            check_weather_data_feasibility(target_fields, grid=target_problem.evaluator.grid)
        ),
        "sources": [
            asdict(check_weather_data_feasibility(item["fields"], grid=item["problem"].evaluator.grid))
            for item in sources
        ],
    }
    return raw_results, feasibility


def main() -> None:
    rows = []
    feasibility = []
    for target_index in range(1, TARGET_COUNT + 1):
        target_rows, target_feasibility = run_target(target_index)
        rows.extend(target_rows)
        feasibility.append({"target_index": target_index, **target_feasibility})

    summary = {}
    for strategy in STRATEGIES:
        strategy_rows = [row for row in rows if row["strategy"] == strategy]
        summary[strategy] = {
            "hypervolume": summarize([row["hypervolume"] for row in strategy_rows]),
            "igd_plus": summarize([row["igd_plus"] for row in strategy_rows]),
            "hypervolume_gain": summarize([row["hypervolume_gain"] for row in strategy_rows]),
            "igd_plus_improvement": summarize(
                [row["igd_plus_improvement"] for row in strategy_rows]
            ),
            "negative_migration_rate": float(
                np.mean([row["negative_migration"] for row in strategy_rows])
            ),
            "recovery_evaluations": summarize(
                [
                    value
                    for row in strategy_rows
                    for value in [row["recovery_evaluations"]]
                    if value is not None
                ]
            ),
            "feasible_rate": summarize([row["feasible_rate"] for row in strategy_rows]),
            "evaluation_count": summarize([row["evaluation_count"] for row in strategy_rows]),
        }
    constraint_summary = {}
    for level in ("normal", "tight", "extreme"):
        level_rows = [row for row in rows if row["constraint_level"] == level]
        constraint_summary[level] = {
            "feasible_rate": summarize([row["feasible_rate"] for row in level_rows]),
            "negative_migration_rate": float(
                np.mean([row["negative_migration"] for row in level_rows])
            ),
            "hypervolume_gain": summarize([row["hypervolume_gain"] for row in level_rows]),
        }

    paired = []
    for strategy in STRATEGIES[1:]:
        strategy_by_target = {
            row["target_index"]: row for row in rows if row["strategy"] == strategy
        }
        cold_by_target = {
            row["target_index"]: row for row in rows if row["strategy"] == "cold_start"
        }
        hv_differences = np.asarray(
            [
                strategy_by_target[index]["hypervolume"]
                - cold_by_target[index]["hypervolume"]
                for index in sorted(strategy_by_target)
            ],
            dtype=float,
        )
        igd_differences = np.asarray(
            [
                cold_by_target[index]["igd_plus"]
                - strategy_by_target[index]["igd_plus"]
                for index in sorted(strategy_by_target)
            ],
            dtype=float,
        )
        paired.append(
            {
                "strategy": strategy,
                "hypervolume_better_count": int(np.sum(hv_differences > 1e-12)),
                "hypervolume_mean_difference": float(np.mean(hv_differences)),
                "hypervolume_sign_test_p_value": sign_test_p_value(hv_differences),
                "igd_plus_better_count": int(np.sum(igd_differences > 1e-12)),
                "igd_plus_mean_improvement": float(np.mean(igd_differences)),
                "igd_plus_sign_test_p_value": sign_test_p_value(igd_differences),
            }
        )

    report = {
        "experiment": "week7_transfer_strategy_validation_and_data_feasibility",
        "data_type": "controlled_synthetic_weather_ensemble",
        "strategies": list(STRATEGIES),
        "target_count": TARGET_COUNT,
        "source_count_per_target": 4,
        "population_size": POPULATION_SIZE,
        "generations": GENERATIONS,
        "same_evaluation_budget": True,
        "evaluation_count_per_run": POPULATION_SIZE * (GENERATIONS + 1),
        "reference_point": REFERENCE_POINT.tolist(),
        "summary": summary,
        "constraint_pressure_summary": constraint_summary,
        "paired_comparisons_vs_cold_start": paired,
        "data_feasibility": {
            "all_passed": all(
                item["target"]["feasible"]
                and all(source["feasible"] for source in item["sources"])
                for item in feasibility
            ),
            "by_target": feasibility,
        },
        "runs": rows,
    }
    output = ROOT / "results" / "week7_transfer_strategy_feasibility.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary, "paired": paired, "report": str(output)}, indent=2))


if __name__ == "__main__":
    main()
