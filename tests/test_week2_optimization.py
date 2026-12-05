import unittest

import numpy as np

from shipopt import EnsembleVoyageEvaluator, VesselModel, make_controlled_ensemble
from shipopt.metrics import hypervolume, igd_plus
from shipopt.optimization import (
    NSGA2,
    NSGA2Config,
    RouteSpeedIndividual,
    RouteSpeedProblem,
    FixedRouteProblem,
    FixedSpeedProblem,
    fast_non_dominated_sort,
)


class WeekTwoOptimizationTests(unittest.TestCase):
    def setUp(self):
        grid, weather_fields = make_controlled_ensemble(
            scenario_count=4, nx=15, ny=11, time_count=3, seed=11
        )
        evaluator = EnsembleVoyageEvaluator(
            grid=grid,
            weather_fields=weather_fields,
            vessel=VesselModel(),
            cvar_alpha=0.90,
            speed_bounds=(12.0, 20.0),
        )
        self.problem = RouteSpeedProblem(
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

    def test_random_individual_has_valid_mixed_variables(self):
        individual = self.problem.random_individual(np.random.default_rng(3))
        self.assertEqual(len(individual.route_genes), 3)
        self.assertEqual(len(individual.speeds), 4)
        self.assertTrue(all(0 <= gene < 3 for gene in individual.route_genes))
        self.assertTrue(np.all((individual.speeds >= 12.0) & (individual.speeds <= 20.0)))
        self.assertTrue(self.problem.is_route_valid(individual))

    def test_crossover_and_mutation_preserve_variable_shapes(self):
        rng = np.random.default_rng(4)
        first = self.problem.random_individual(rng)
        second = self.problem.random_individual(rng)
        child_a, child_b = self.problem.crossover(first, second, rng)
        child_a = self.problem.mutate(child_a, rng, probability=1.0)
        child_b = self.problem.mutate(child_b, rng, probability=1.0)
        for child in (child_a, child_b):
            self.assertIsInstance(child, RouteSpeedIndividual)
            self.assertEqual(len(child.route_genes), 3)
            self.assertEqual(len(child.speeds), 4)
            self.assertTrue(np.all((child.speeds >= 12.0) & (child.speeds <= 20.0)))
            self.assertTrue(self.problem.is_route_valid(child))

    def test_fast_non_dominated_sort_respects_minimization(self):
        individuals = [
            RouteSpeedIndividual((0, 0, 0), np.full(4, 15.0), objectives=(1.0, 3.0, 3.0), feasible=True),
            RouteSpeedIndividual((0, 0, 1), np.full(4, 15.0), objectives=(2.0, 2.0, 3.0), feasible=True),
            RouteSpeedIndividual((0, 1, 1), np.full(4, 15.0), objectives=(3.0, 3.0, 3.0), feasible=True),
        ]
        fronts = fast_non_dominated_sort(individuals)
        self.assertEqual(len(fronts[0]), 2)
        self.assertEqual(len(fronts[1]), 1)

    def test_nsga2_returns_evaluated_pareto_front(self):
        optimizer = NSGA2(
            self.problem,
            NSGA2Config(population_size=8, generations=3, seed=9),
        )
        result = optimizer.run()
        self.assertEqual(len(result.population), 8)
        self.assertGreater(result.evaluation_count, 0)
        self.assertGreaterEqual(len(result.front), 1)
        self.assertTrue(all(ind.objectives is not None for ind in result.front))

    def test_metrics_have_expected_order(self):
        points = np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
        reference = np.array([3.0, 3.0, 3.0])
        self.assertGreater(hypervolume(points, reference), 0.0)
        self.assertAlmostEqual(igd_plus(points, points), 0.0)

    def test_fixed_speed_problem_keeps_speed_vector_constant(self):
        fixed = FixedSpeedProblem(
            self.problem,
            fixed_speeds=np.full(self.problem.speed_dimension, 15.0),
        )
        rng = np.random.default_rng(12)
        individual = fixed.random_individual(rng)
        mutated = fixed.mutate(individual, rng, probability=1.0)
        self.assertTrue(np.allclose(individual.speeds, 15.0))
        self.assertTrue(np.allclose(mutated.speeds, 15.0))
        self.assertNotEqual(len(set(mutated.route_genes)), 0)

    def test_fixed_route_problem_keeps_route_genes_constant(self):
        fixed = FixedRouteProblem(self.problem, fixed_route_genes=(1, 1, 1))
        rng = np.random.default_rng(13)
        individual = fixed.random_individual(rng)
        mutated = fixed.mutate(individual, rng, probability=1.0)
        self.assertEqual(individual.route_genes, (1, 1, 1))
        self.assertEqual(mutated.route_genes, (1, 1, 1))
        self.assertTrue(np.all((mutated.speeds >= 12.0) & (mutated.speeds <= 20.0)))

    def test_three_search_modes_use_the_same_evaluation_budget(self):
        problems = (
            self.problem,
            FixedSpeedProblem(self.problem, np.full(4, 15.0)),
            FixedRouteProblem(self.problem, (1, 1, 1)),
        )
        counts = []
        for problem in problems:
            result = NSGA2(problem, NSGA2Config(population_size=6, generations=2, seed=14)).run()
            counts.append(result.evaluation_count)
        self.assertEqual(counts, [18, 18, 18])


if __name__ == "__main__":
    unittest.main()
