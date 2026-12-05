from __future__ import annotations

import json
from pathlib import Path
import sys
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shipopt import EnsembleVoyageEvaluator, VesselModel, make_controlled_ensemble


def main() -> None:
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
    route = [(120.0, 27.0), (124.0, 27.0), (128.0, 27.0), (130.0, 27.0)]
    result = evaluator.evaluate(
        route=route,
        speeds=[15.0, 15.0, 15.0],
        departure_time=0.0,
        arrival_window=(0.0, 100.0),
    )
    scenario_losses = [
        sum(leg.risk for leg in scenario.legs)
        for scenario in result.scenario_results
    ]
    report = {
        "data_type": "controlled_synthetic_weather_ensemble",
        "scenario_count": len(weather_fields),
        "grid_shape": [len(grid.y), len(grid.x)],
        "longitude_range": [float(grid.x[0]), float(grid.x[-1])],
        "latitude_range": [float(grid.y[0]), float(grid.y[-1])],
        "time_step_hours": 6,
        "route": route,
        "speed_knots": [15.0, 15.0, 15.0],
        "feasible": result.feasible,
        "constraint_violation": result.constraint_violation,
        "expected_fuel": result.expected_fuel,
        "expected_time_hours": result.expected_time,
        "expected_operational_loss": result.expected_loss,
        "cvar_operational_loss": result.cvar_loss,
        "mean_scenario_risk": mean(scenario_losses),
        "max_scenario_risk": max(scenario_losses),
        "elevated_wind_scenario_count": int(sum(float(field.wind_speed.max()) > 15.0 for field in weather_fields)),
    }
    output = ROOT / "results" / "week1_controlled_report.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
