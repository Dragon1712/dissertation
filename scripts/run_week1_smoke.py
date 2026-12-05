"""Run a deterministic Week-1 smoke experiment."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shipopt import VesselModel, VoyageEvaluator, make_synthetic_environment


def main() -> None:
    grid, weather = make_synthetic_environment(nx=21, ny=21, time_count=5)
    evaluator = VoyageEvaluator(grid, weather, VesselModel())
    result = evaluator.evaluate_voyage(
        route=[(0.0, 0.0), (1.0, 0.5), (2.0, 1.0)],
        speeds=[15.0, 15.0],
        departure_time=0.0,
        arrival_window=(0.0, 10.0),
    )
    print("Week-1 smoke experiment")
    print(f"feasible={result.feasible}")
    print(f"fuel={result.total_fuel:.4f}")
    print(f"time={result.total_time:.4f}")
    print(f"cvar_loss={result.cvar_loss:.4f}")
    print(f"objectives={tuple(round(value, 4) for value in result.objectives)}")


if __name__ == "__main__":
    main()
