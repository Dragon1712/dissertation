import unittest

import numpy as np

from shipopt.environment import (
    GridMap,
    WeatherField,
    VesselModel,
    VoyageEvaluator,
)
from shipopt.scenarios import EnsembleVoyageEvaluator


class WeekOneEnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.grid = GridMap(
            x=np.array([0.0, 1.0, 2.0]),
            y=np.array([0.0, 1.0, 2.0]),
            navigable=np.ones((3, 3), dtype=bool),
        )
        self.weather = WeatherField(
            x=self.grid.x,
            y=self.grid.y,
            times=np.array([0.0, 6.0]),
            wind_speed=np.ones((2, 3, 3)) * 10.0,
            wind_direction=np.zeros((2, 3, 3)),
            wave_height=np.ones((2, 3, 3)) * 2.0,
            current_speed=np.ones((2, 3, 3)) * 0.5,
            current_direction=np.zeros((2, 3, 3)),
        )
        self.vessel = VesselModel()
        self.evaluator = VoyageEvaluator(self.grid, self.weather, self.vessel)

    def test_weather_interpolation_returns_expected_state(self):
        state = self.weather.sample(x=1.0, y=1.0, time=3.0)
        self.assertAlmostEqual(state.wind_speed, 10.0)
        self.assertAlmostEqual(state.wave_height, 2.0)
        self.assertAlmostEqual(state.current_speed, 0.5)

    def test_grid_rejects_route_through_non_navigable_cell(self):
        grid = GridMap(
            x=np.array([0.0, 1.0]),
            y=np.array([0.0, 1.0]),
            navigable=np.array([[True, False], [True, True]]),
        )
        with self.assertRaises(ValueError):
            grid.validate_route([(0.0, 0.0), (1.0, 0.0)])

    def test_single_leg_evaluation_has_positive_fuel_and_time(self):
        result = self.evaluator.evaluate_leg(
            start=(0.0, 0.0), end=(1.0, 0.0), speed=15.0, departure_time=0.0
        )
        self.assertGreater(result.distance, 0.0)
        self.assertGreater(result.travel_time, 0.0)
        self.assertGreater(result.fuel, 0.0)
        self.assertGreaterEqual(result.risk, 0.0)

    def test_voyage_evaluation_reports_feasible_route_and_objectives(self):
        result = self.evaluator.evaluate_voyage(
            route=[(0.0, 0.0), (1.0, 0.0), (2.0, 1.0)],
            speeds=[15.0, 15.0],
            departure_time=0.0,
            arrival_window=(0.0, 10.0),
        )
        self.assertTrue(result.feasible)
        self.assertEqual(len(result.legs), 2)
        self.assertEqual(len(result.objectives), 3)
        self.assertAlmostEqual(result.objectives[0], result.total_fuel)
        self.assertAlmostEqual(result.objectives[1], result.total_time)
        self.assertAlmostEqual(result.objectives[2], result.cvar_loss)

    def test_geographic_grid_uses_great_circle_distance(self):
        grid = GridMap(
            x=np.array([120.0, 121.0]),
            y=np.array([30.0, 31.0]),
            navigable=np.ones((2, 2), dtype=bool),
            geographic=True,
        )
        self.assertAlmostEqual(grid.distance((120.0, 30.0), (121.0, 30.0)), 96.3, delta=1.0)

    def test_route_segment_crossing_obstacle_is_rejected(self):
        grid = GridMap(
            x=np.array([0.0, 1.0, 2.0]),
            y=np.array([0.0, 1.0, 2.0]),
            navigable=np.array(
                [[True, True, True], [True, False, True], [True, True, True]]
            ),
        )
        with self.assertRaises(ValueError):
            grid.validate_route([(0.0, 0.0), (2.0, 2.0)])

    def test_ensemble_cvar_responds_to_storm_scenario(self):
        storm = WeatherField(
            x=self.grid.x,
            y=self.grid.y,
            times=np.array([0.0, 6.0]),
            wind_speed=np.ones((2, 3, 3)) * 25.0,
            wind_direction=np.zeros((2, 3, 3)),
            wave_height=np.ones((2, 3, 3)) * 5.0,
            current_speed=np.ones((2, 3, 3)) * 0.5,
            current_direction=np.zeros((2, 3, 3)),
        )
        ensemble = EnsembleVoyageEvaluator(
            grid=self.grid,
            weather_fields=[self.weather, storm],
            vessel=self.vessel,
            cvar_alpha=0.90,
        )
        result = ensemble.evaluate(
            route=[(0.0, 0.0), (1.0, 0.0), (2.0, 1.0)],
            speeds=[15.0, 15.0],
            departure_time=0.0,
            arrival_window=(0.0, 10.0),
        )
        self.assertEqual(len(result.scenario_results), 2)
        self.assertGreater(result.cvar_loss, result.expected_loss)
        self.assertTrue(result.feasible)


if __name__ == "__main__":
    unittest.main()

