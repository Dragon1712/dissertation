import unittest

import numpy as np

from shipopt import (
    CooperativeRouteSpeedProblem,
    EnsembleVoyageEvaluator,
    NSGA2,
    NSGA2Config,
    RouteSpeedProblem,
    VesselModel,
    make_controlled_ensemble,
)


class WeekFourFiveCooperationTests(unittest.TestCase):
    def setUp(self):
        grid, weather_fields = make_controlled_ensemble(
            scenario_count=4,
            nx=15,
            ny=11,
            time_count=3,
            seed=15,
            temporal_variability=1.0,
        )
        evaluator = EnsembleVoyageEvaluator(
            grid=grid,
            weather_fields=weather_fields,
            vessel=VesselModel(),
            cvar_alpha=0.90,
            speed_bounds=(12.0, 20.0),
        )
        self.base = RouteSpeedProblem(
            evaluator=evaluator,
            start=(120.0, 27.0),
            end=(130.0, 27.0),
            waypoint_layers=(
                ((123.0, 26.0), (123.0, 27.0), (123.0, 28.0)),
                ((126.0, 26.0), (126.0, 27.0), (126.0, 28.0)),
                ((128.0, 26.0), (128.0, 27.0), (128.0, 28.0)),
            ),
            speed_bounds=(12.0, 20.0),
            arrival_window=(0.0, 100.0),
        )

    def test_cooperative_mutation_returns_valid_individual(self):
        cooperative = CooperativeRouteSpeedProblem(self.base)
        rng = np.random.default_rng(22)
        individual = self.base.random_individual(rng)
        mutated = cooperative.mutate(individual, rng, probability=1.0)
        self.assertTrue(cooperative.is_route_valid(mutated))
        self.assertEqual(len(mutated.route_genes), 3)
        self.assertEqual(len(mutated.speeds), 4)
        self.assertTrue(np.all((mutated.speeds >= 12.0) & (mutated.speeds <= 20.0)))

    def test_cooperative_synchronization_changes_adjacent_speed_when_leg_changes(self):
        cooperative = CooperativeRouteSpeedProblem(
            self.base,
            synchronize=True,
            local_speed_mutation=False,
            global_speed_mutation=False,
        )
        individual = self.base.random_individual(np.random.default_rng(3))
        individual.route_genes = (0, 0, 0)
        individual.speeds = np.full(4, 15.0)
        changed = cooperative.synchronize_speeds(
            individual,
            old_route_genes=(1, 1, 1),
        )
        self.assertTrue(np.any(np.abs(changed.speeds - 15.0) > 1e-9))
        self.assertTrue(np.all((changed.speeds >= 12.0) & (changed.speeds <= 20.0)))

    def test_ablation_flags_are_preserved(self):
        ablated = CooperativeRouteSpeedProblem(
            self.base,
            synchronize=False,
            local_speed_mutation=True,
            global_speed_mutation=False,
        )
        self.assertFalse(ablated.synchronize_enabled)
        self.assertTrue(ablated.local_speed_mutation_enabled)
        self.assertFalse(ablated.global_speed_mutation_enabled)

    def test_cooperative_nsga2_uses_same_evaluation_budget(self):
        optimizer = NSGA2(
            CooperativeRouteSpeedProblem(self.base),
            NSGA2Config(population_size=6, generations=2, seed=24),
        )
        result = optimizer.run()
        self.assertEqual(result.evaluation_count, 18)
        self.assertGreaterEqual(len(result.front), 1)


if __name__ == "__main__":
    unittest.main()
