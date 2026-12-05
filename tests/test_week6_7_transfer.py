import unittest
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from shipopt import (
    WeatherField,
    check_weather_data_feasibility,
    decision_related_weather_distance,
    global_weather_distance,
    migrate_population,
    spearman_rank_correlation,
    make_controlled_ensemble,
    EnsembleVoyageEvaluator,
    RouteSpeedProblem,
    VesselModel,
    NSGA2,
    NSGA2Config,
)
from run_week6_weather_distance import apply_weather_shift  # noqa: E402


class WeekSixSevenTransferTests(unittest.TestCase):
    def setUp(self):
        self.grid, self.fields = make_controlled_ensemble(
            scenario_count=2,
            nx=9,
            ny=7,
            time_count=3,
            seed=31,
            temporal_variability=1.0,
        )

    def test_global_weather_distance_is_zero_for_identical_fields(self):
        self.assertAlmostEqual(
            global_weather_distance(self.fields, self.fields), 0.0
        )

    def test_decision_distance_changes_when_weather_changes_on_route(self):
        source = self.fields
        target = tuple(
            WeatherField(
                x=field.x,
                y=field.y,
                times=field.times,
                wind_speed=field.wind_speed + 2.0,
                wind_direction=field.wind_direction,
                wave_height=field.wave_height,
                current_speed=field.current_speed,
                current_direction=field.current_direction,
            )
            for field in source
        )
        route = [(120.0, 27.0), (125.0, 27.0), (130.0, 27.0)]
        distance = decision_related_weather_distance(
            source,
            target,
            route,
            sample_times=[0.0, 6.0, 12.0],
        )
        self.assertGreater(distance, 0.0)

    def test_spearman_rank_correlation_handles_monotone_and_ties(self):
        self.assertAlmostEqual(
            spearman_rank_correlation([1, 2, 3], [9, 4, 1]), -1.0
        )
        self.assertAlmostEqual(
            spearman_rank_correlation([1, 1, 2], [4, 4, 7]), 1.0
        )

    def test_migrate_population_re_evaluates_on_target_problem(self):
        evaluator = EnsembleVoyageEvaluator(
            grid=self.grid,
            weather_fields=self.fields,
            vessel=VesselModel(),
            speed_bounds=(12.0, 20.0),
        )
        problem = RouteSpeedProblem(
            evaluator=evaluator,
            start=(120.0, 27.0),
            end=(130.0, 27.0),
            waypoint_layers=(
                ((123.0, 26.0), (123.0, 27.0), (123.0, 28.0)),
                ((126.0, 26.0), (126.0, 27.0), (126.0, 28.0)),
            ),
            speed_bounds=(12.0, 20.0),
            arrival_window=(0.0, 100.0),
        )
        source_population = [
            problem.evaluate(problem.random_individual(np.random.default_rng(seed)))
            for seed in (1, 2, 3)
        ]
        migrated = migrate_population(source_population, problem, population_size=4, seed=9)
        self.assertEqual(len(migrated), 4)
        self.assertTrue(all(ind.objectives is not None for ind in migrated))
        self.assertTrue(all(ind.speeds is not source_population[0].speeds for ind in migrated[:3]))

    def test_data_feasibility_report_accepts_controlled_ensemble(self):
        report = check_weather_data_feasibility(self.fields, grid=self.grid)
        self.assertTrue(report.feasible)
        self.assertEqual(report.missing_fraction, 0.0)
        self.assertEqual(report.issues, ())

    def test_data_feasibility_report_rejects_nan_and_negative_values(self):
        field = self.fields[0]
        wind_speed = np.array(field.wind_speed, copy=True)
        wind_speed[0, 0, 0] = np.nan
        wind_speed[0, 0, 1] = -1.0
        invalid = WeatherField(
            x=field.x,
            y=field.y,
            times=field.times,
            wind_speed=wind_speed,
            wind_direction=field.wind_direction,
            wave_height=field.wave_height,
            current_speed=field.current_speed,
            current_direction=field.current_direction,
        )
        report = check_weather_data_feasibility((invalid,), grid=self.grid)
        self.assertFalse(report.feasible)
        self.assertGreater(report.missing_fraction, 0.0)
        self.assertTrue(any("non-finite" in issue for issue in report.issues))
        self.assertTrue(any("negative" in issue for issue in report.issues))

    def test_nsga2_re_evaluates_initial_population_with_fixed_budget(self):
        evaluator = EnsembleVoyageEvaluator(
            grid=self.grid,
            weather_fields=self.fields,
            vessel=VesselModel(),
            speed_bounds=(12.0, 20.0),
        )
        problem = RouteSpeedProblem(
            evaluator=evaluator,
            start=(120.0, 27.0),
            end=(130.0, 27.0),
            waypoint_layers=(
                ((123.0, 26.0), (123.0, 27.0), (123.0, 28.0)),
                ((126.0, 26.0), (126.0, 27.0), (126.0, 28.0)),
            ),
            speed_bounds=(12.0, 20.0),
            arrival_window=(0.0, 100.0),
        )
        source = [
            problem.evaluate(problem.random_individual(np.random.default_rng(seed)))
            for seed in (5, 6, 7)
        ]
        result = NSGA2(
            problem,
            NSGA2Config(population_size=4, generations=2, seed=12),
        ).run(initial_population=source)
        self.assertEqual(len(result.population), 4)
        self.assertEqual(result.evaluation_count, 12)
        self.assertTrue(all(item.objectives is not None for item in result.population))
        self.assertTrue(all(item is not source[0] for item in result.population))

    def test_local_weather_shift_separates_global_and_decision_distance(self):
        route = [(120.0, 27.0), (125.0, 27.0), (130.0, 27.0)]
        sample_times = [0.0, 6.0, 12.0]
        route_target = apply_weather_shift(self.fields, "route", 2.0)
        off_route_target = apply_weather_shift(self.fields, "off_route", 2.0)
        route_decision = decision_related_weather_distance(
            self.fields, route_target, route, sample_times
        )
        off_route_decision = decision_related_weather_distance(
            self.fields, off_route_target, route, sample_times
        )
        self.assertGreater(route_decision, off_route_decision)
        self.assertGreater(global_weather_distance(self.fields, route_target), 0.0)
        self.assertGreater(global_weather_distance(self.fields, off_route_target), 0.0)


if __name__ == "__main__":
    unittest.main()
