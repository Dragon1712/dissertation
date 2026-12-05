"""Mixed discrete-route and continuous-speed NSGA-II baseline."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Sequence

import numpy as np

from .metrics import hypervolume
from .scenarios import EnsembleVoyageEvaluator


@dataclass
class RouteSpeedIndividual:
    route_genes: tuple[int, ...]
    speeds: np.ndarray
    objectives: tuple[float, float, float] | None = None
    feasible: bool = False
    constraint_violation: float = float("inf")
    rank: int = 0
    crowding_distance: float = 0.0

    def clone(self) -> "RouteSpeedIndividual":
        return RouteSpeedIndividual(
            route_genes=tuple(self.route_genes),
            speeds=np.array(self.speeds, dtype=float, copy=True),
            objectives=self.objectives,
            feasible=self.feasible,
            constraint_violation=self.constraint_violation,
            rank=self.rank,
            crowding_distance=self.crowding_distance,
        )


class RouteSpeedProblem:
    def __init__(
        self,
        evaluator: EnsembleVoyageEvaluator,
        start: tuple[float, float],
        end: tuple[float, float],
        waypoint_layers: Sequence[Sequence[tuple[float, float]]],
        speed_bounds: tuple[float, float] = (12.0, 20.0),
        arrival_window: tuple[float, float] | None = (0.0, 100.0),
    ) -> None:
        if not waypoint_layers:
            raise ValueError("at least one waypoint layer is required")
        if speed_bounds[0] <= 0 or speed_bounds[0] > speed_bounds[1]:
            raise ValueError("speed_bounds must be positive and ordered")
        self.evaluator = evaluator
        self.start = start
        self.end = end
        self.waypoint_layers = tuple(tuple(layer) for layer in waypoint_layers)
        if any(not layer for layer in self.waypoint_layers):
            raise ValueError("each waypoint layer must contain at least one point")
        self.speed_bounds = speed_bounds
        self.arrival_window = arrival_window

    @property
    def route_length(self) -> int:
        return len(self.waypoint_layers) + 2

    @property
    def speed_dimension(self) -> int:
        return self.route_length - 1

    def build_route(self, individual: RouteSpeedIndividual) -> list[tuple[float, float]]:
        if len(individual.route_genes) != len(self.waypoint_layers):
            raise ValueError("route gene count does not match waypoint layers")
        waypoints = [
            layer[index]
            for layer, index in zip(self.waypoint_layers, individual.route_genes)
        ]
        return [self.start, *waypoints, self.end]

    def is_route_valid(self, individual: RouteSpeedIndividual) -> bool:
        try:
            self.evaluator.grid.validate_route(self.build_route(individual))
        except ValueError:
            return False
        return True

    def repair(self, individual: RouteSpeedIndividual) -> RouteSpeedIndividual:
        genes = tuple(
            min(max(int(gene), 0), len(layer) - 1)
            for gene, layer in zip(individual.route_genes, self.waypoint_layers)
        )
        speeds = np.clip(
            np.asarray(individual.speeds, dtype=float),
            self.speed_bounds[0],
            self.speed_bounds[1],
        )
        if len(speeds) != self.speed_dimension:
            raise ValueError("speed vector length does not match route dimension")
        repaired = RouteSpeedIndividual(genes, speeds)
        if self.is_route_valid(repaired):
            return repaired
        for candidate in product(*(range(len(layer)) for layer in self.waypoint_layers)):
            repaired = RouteSpeedIndividual(tuple(candidate), speeds.copy())
            if self.is_route_valid(repaired):
                return repaired
        raise ValueError("no feasible waypoint combination exists")

    def random_individual(self, rng: np.random.Generator) -> RouteSpeedIndividual:
        genes = tuple(
            int(rng.integers(0, len(layer))) for layer in self.waypoint_layers
        )
        speeds = rng.uniform(
            self.speed_bounds[0], self.speed_bounds[1], self.speed_dimension
        )
        return self.repair(RouteSpeedIndividual(genes, speeds))

    def evaluate(self, individual: RouteSpeedIndividual) -> RouteSpeedIndividual:
        repaired = self.repair(individual)
        result = self.evaluator.evaluate(
            route=self.build_route(repaired),
            speeds=repaired.speeds,
            departure_time=0.0,
            arrival_window=self.arrival_window,
        )
        repaired.objectives = result.objectives
        repaired.feasible = result.feasible
        repaired.constraint_violation = result.constraint_violation
        return repaired

    def crossover(
        self,
        first: RouteSpeedIndividual,
        second: RouteSpeedIndividual,
        rng: np.random.Generator,
    ) -> tuple[RouteSpeedIndividual, RouteSpeedIndividual]:
        route_length = len(self.waypoint_layers)
        if route_length > 1:
            cut = int(rng.integers(1, route_length))
            genes_a = first.route_genes[:cut] + second.route_genes[cut:]
            genes_b = second.route_genes[:cut] + first.route_genes[cut:]
        else:
            genes_a = first.route_genes
            genes_b = second.route_genes
        alpha = rng.uniform(0.0, 1.0, self.speed_dimension)
        speeds_a = alpha * first.speeds + (1.0 - alpha) * second.speeds
        speeds_b = alpha * second.speeds + (1.0 - alpha) * first.speeds
        return (
            self.repair(RouteSpeedIndividual(genes_a, speeds_a)),
            self.repair(RouteSpeedIndividual(genes_b, speeds_b)),
        )

    def mutate(
        self,
        individual: RouteSpeedIndividual,
        rng: np.random.Generator,
        probability: float,
        speed_mutation_std: float = 0.8,
    ) -> RouteSpeedIndividual:
        genes = list(individual.route_genes)
        for index, layer in enumerate(self.waypoint_layers):
            if rng.random() < probability:
                genes[index] = int(rng.integers(0, len(layer)))
        speeds = np.array(individual.speeds, dtype=float, copy=True)
        for index in range(len(speeds)):
            if rng.random() < probability:
                speeds[index] += rng.normal(0.0, speed_mutation_std)
        return self.repair(RouteSpeedIndividual(tuple(genes), speeds))


class FixedSpeedProblem(RouteSpeedProblem):
    """Route-only search with one fixed speed vector."""

    def __init__(
        self,
        base_problem: RouteSpeedProblem,
        fixed_speeds: Sequence[float],
    ) -> None:
        super().__init__(
            evaluator=base_problem.evaluator,
            start=base_problem.start,
            end=base_problem.end,
            waypoint_layers=base_problem.waypoint_layers,
            speed_bounds=base_problem.speed_bounds,
            arrival_window=base_problem.arrival_window,
        )
        fixed = np.asarray(fixed_speeds, dtype=float)
        if len(fixed) != self.speed_dimension:
            raise ValueError("fixed_speeds length does not match route dimension")
        self.fixed_speeds = np.clip(fixed, self.speed_bounds[0], self.speed_bounds[1])

    def random_individual(self, rng: np.random.Generator) -> RouteSpeedIndividual:
        genes = tuple(
            int(rng.integers(0, len(layer))) for layer in self.waypoint_layers
        )
        return self.repair(RouteSpeedIndividual(genes, self.fixed_speeds.copy()))

    def crossover(
        self,
        first: RouteSpeedIndividual,
        second: RouteSpeedIndividual,
        rng: np.random.Generator,
    ) -> tuple[RouteSpeedIndividual, RouteSpeedIndividual]:
        if len(self.waypoint_layers) > 1:
            cut = int(rng.integers(1, len(self.waypoint_layers)))
            genes_a = first.route_genes[:cut] + second.route_genes[cut:]
            genes_b = second.route_genes[:cut] + first.route_genes[cut:]
        else:
            genes_a = genes_b = first.route_genes
        return (
            self.repair(RouteSpeedIndividual(genes_a, self.fixed_speeds.copy())),
            self.repair(RouteSpeedIndividual(genes_b, self.fixed_speeds.copy())),
        )

    def mutate(
        self,
        individual: RouteSpeedIndividual,
        rng: np.random.Generator,
        probability: float,
        speed_mutation_std: float = 0.8,
    ) -> RouteSpeedIndividual:
        genes = list(individual.route_genes)
        for index, layer in enumerate(self.waypoint_layers):
            if rng.random() < probability:
                genes[index] = int(rng.integers(0, len(layer)))
        return self.repair(RouteSpeedIndividual(tuple(genes), self.fixed_speeds.copy()))


class FixedRouteProblem(RouteSpeedProblem):
    """Speed-only search with one fixed route."""

    def __init__(
        self,
        base_problem: RouteSpeedProblem,
        fixed_route_genes: Sequence[int],
    ) -> None:
        super().__init__(
            evaluator=base_problem.evaluator,
            start=base_problem.start,
            end=base_problem.end,
            waypoint_layers=base_problem.waypoint_layers,
            speed_bounds=base_problem.speed_bounds,
            arrival_window=base_problem.arrival_window,
        )
        genes = tuple(int(gene) for gene in fixed_route_genes)
        if len(genes) != len(self.waypoint_layers):
            raise ValueError("fixed_route_genes length does not match waypoint layers")
        self.fixed_route_genes = tuple(
            min(max(gene, 0), len(layer) - 1)
            for gene, layer in zip(genes, self.waypoint_layers)
        )
        fixed = RouteSpeedIndividual(self.fixed_route_genes, np.full(self.speed_dimension, self.speed_bounds[0]))
        if not self.is_route_valid(fixed):
            raise ValueError("fixed route is infeasible")

    def random_individual(self, rng: np.random.Generator) -> RouteSpeedIndividual:
        speeds = rng.uniform(
            self.speed_bounds[0], self.speed_bounds[1], self.speed_dimension
        )
        return self.repair(RouteSpeedIndividual(self.fixed_route_genes, speeds))

    def crossover(
        self,
        first: RouteSpeedIndividual,
        second: RouteSpeedIndividual,
        rng: np.random.Generator,
    ) -> tuple[RouteSpeedIndividual, RouteSpeedIndividual]:
        alpha = rng.uniform(0.0, 1.0, self.speed_dimension)
        speeds_a = alpha * first.speeds + (1.0 - alpha) * second.speeds
        speeds_b = alpha * second.speeds + (1.0 - alpha) * first.speeds
        return (
            self.repair(RouteSpeedIndividual(self.fixed_route_genes, speeds_a)),
            self.repair(RouteSpeedIndividual(self.fixed_route_genes, speeds_b)),
        )

    def mutate(
        self,
        individual: RouteSpeedIndividual,
        rng: np.random.Generator,
        probability: float,
        speed_mutation_std: float = 0.8,
    ) -> RouteSpeedIndividual:
        speeds = np.array(individual.speeds, dtype=float, copy=True)
        for index in range(len(speeds)):
            if rng.random() < probability:
                speeds[index] += rng.normal(0.0, speed_mutation_std)
        return self.repair(RouteSpeedIndividual(self.fixed_route_genes, speeds))


class CooperativeRouteSpeedProblem(RouteSpeedProblem):
    """Joint search with route-aware speed synchronization and ablations.

    A route mutation changes at most two adjacent legs. The synchronization
    operator rescales those leg speeds by the ratio of new to old leg length,
    preserving the approximate travel time of the affected portions before a
    local speed mutation is applied.
    """

    def __init__(
        self,
        base_problem: RouteSpeedProblem,
        synchronize: bool = True,
        local_speed_mutation: bool = True,
        global_speed_mutation: bool = True,
    ) -> None:
        super().__init__(
            evaluator=base_problem.evaluator,
            start=base_problem.start,
            end=base_problem.end,
            waypoint_layers=base_problem.waypoint_layers,
            speed_bounds=base_problem.speed_bounds,
            arrival_window=base_problem.arrival_window,
        )
        self.synchronize_enabled = synchronize
        self.local_speed_mutation_enabled = local_speed_mutation
        self.global_speed_mutation_enabled = global_speed_mutation

    def synchronize_speeds(
        self,
        individual: RouteSpeedIndividual,
        old_route_genes: Sequence[int],
    ) -> RouteSpeedIndividual:
        old_route = self.build_route(
            RouteSpeedIndividual(tuple(old_route_genes), individual.speeds)
        )
        new_route = self.build_route(individual)
        old_distances = self._route_distances(old_route)
        new_distances = self._route_distances(new_route)
        speeds = np.array(individual.speeds, dtype=float, copy=True)
        changed_genes = [
            index
            for index, (old, new) in enumerate(
                zip(old_route_genes, individual.route_genes)
            )
            if old != new
        ]
        affected_legs = {
            leg
            for gene_index in changed_genes
            for leg in (gene_index, gene_index + 1)
            if leg < len(speeds)
        }
        for leg in affected_legs:
            if old_distances[leg] > 0.0:
                speeds[leg] *= new_distances[leg] / old_distances[leg]
        return self.repair(RouteSpeedIndividual(individual.route_genes, speeds))

    def mutate(
        self,
        individual: RouteSpeedIndividual,
        rng: np.random.Generator,
        probability: float,
        speed_mutation_std: float = 0.8,
    ) -> RouteSpeedIndividual:
        old_route_genes = tuple(individual.route_genes)
        genes = list(old_route_genes)
        for index, layer in enumerate(self.waypoint_layers):
            if rng.random() < probability:
                genes[index] = int(rng.integers(0, len(layer)))
        candidate = RouteSpeedIndividual(tuple(genes), np.array(individual.speeds, copy=True))
        changed_genes = [
            index
            for index, (old, new) in enumerate(zip(old_route_genes, candidate.route_genes))
            if old != new
        ]
        if self.synchronize_enabled and changed_genes:
            candidate = self.synchronize_speeds(candidate, old_route_genes)

        affected_legs = {
            leg
            for gene_index in changed_genes
            for leg in (gene_index, gene_index + 1)
            if leg < self.speed_dimension
        }
        speeds = np.array(candidate.speeds, dtype=float, copy=True)
        if self.local_speed_mutation_enabled:
            for leg in affected_legs:
                if rng.random() < max(probability, 0.5):
                    speeds[leg] += rng.normal(0.0, speed_mutation_std)
        if self.global_speed_mutation_enabled:
            for leg in range(self.speed_dimension):
                if leg not in affected_legs and rng.random() < probability:
                    speeds[leg] += rng.normal(0.0, speed_mutation_std)
        return self.repair(RouteSpeedIndividual(tuple(genes), speeds))

    def _route_distances(self, route: Sequence[tuple[float, float]]) -> np.ndarray:
        return np.asarray(
            [
                self.evaluator.grid.distance(start, end)
                for start, end in zip(route[:-1], route[1:])
            ],
            dtype=float,
        )

@dataclass(frozen=True)
class NSGA2Config:
    population_size: int = 40
    generations: int = 20
    crossover_probability: float = 0.9
    mutation_probability: float | None = None
    speed_mutation_std: float = 0.8
    seed: int = 7
    reference_point: tuple[float, float, float] = (1000.0, 100.0, 1200.0)


@dataclass(frozen=True)
class OptimizationResult:
    population: tuple[RouteSpeedIndividual, ...]
    front: tuple[RouteSpeedIndividual, ...]
    history: tuple[dict[str, float | int], ...]
    evaluation_count: int


class NSGA2:
    def __init__(self, problem: RouteSpeedProblem, config: NSGA2Config) -> None:
        if config.population_size < 2:
            raise ValueError("population_size must be at least 2")
        if config.generations < 1:
            raise ValueError("generations must be positive")
        self.problem = problem
        self.config = config
        self.evaluation_count = 0

    def run(
        self,
        initial_population: Sequence[RouteSpeedIndividual] | None = None,
    ) -> OptimizationResult:
        rng = np.random.default_rng(self.config.seed)
        mutation_probability = self.config.mutation_probability
        if mutation_probability is None:
            mutation_probability = 1.0 / (
                len(self.problem.waypoint_layers) + self.problem.speed_dimension
            )
        population = []
        if initial_population is not None:
            for individual in initial_population[: self.config.population_size]:
                population.append(self.problem.evaluate(individual.clone()))
        while len(population) < self.config.population_size:
            population.append(
                self.problem.evaluate(self.problem.random_individual(rng))
            )
        self.evaluation_count = len(population)
        history = [self._record(population, 0)]
        for generation in range(1, self.config.generations + 1):
            _assign_rank_and_crowding(population)
            offspring = []
            while len(offspring) < self.config.population_size:
                first = _tournament(population, rng)
                second = _tournament(population, rng)
                if rng.random() < self.config.crossover_probability:
                    children = self.problem.crossover(first, second, rng)
                else:
                    children = (first.clone(), second.clone())
                for child in children:
                    mutated = self.problem.mutate(
                        child,
                        rng,
                        mutation_probability,
                        self.config.speed_mutation_std,
                    )
                    offspring.append(self.problem.evaluate(mutated))
                    if len(offspring) >= self.config.population_size:
                        break
            self.evaluation_count += len(offspring)
            population = _environmental_selection(
                population + offspring, self.config.population_size
            )
            history.append(self._record(population, generation))
        _assign_rank_and_crowding(population)
        front = tuple(individual for individual in population if individual.rank == 0)
        return OptimizationResult(tuple(population), front, tuple(history), self.evaluation_count)

    def _record(
        self, population: Sequence[RouteSpeedIndividual], generation: int
    ) -> dict[str, float | int]:
        front = [individual for individual in population if _is_feasible(individual)]
        fronts = fast_non_dominated_sort(front)
        first_front = fronts[0] if fronts else []
        points = np.array([individual.objectives for individual in first_front], dtype=float)
        return {
            "generation": generation,
            "evaluations": self.evaluation_count,
            "feasible_count": len(front),
            "front_size": len(first_front),
            "hypervolume": hypervolume(points, np.asarray(self.config.reference_point)),
        }


def fast_non_dominated_sort(
    population: Sequence[RouteSpeedIndividual],
) -> list[list[RouteSpeedIndividual]]:
    individuals = list(population)
    dominated: list[list[int]] = [[] for _ in individuals]
    domination_count = [0 for _ in individuals]
    first_front: list[int] = []
    for first_index, first in enumerate(individuals):
        for second_index, second in enumerate(individuals):
            if first_index == second_index:
                continue
            if _dominates(first, second):
                dominated[first_index].append(second_index)
            elif _dominates(second, first):
                domination_count[first_index] += 1
        if domination_count[first_index] == 0:
            first_front.append(first_index)

    fronts: list[list[RouteSpeedIndividual]] = []
    current = first_front
    while current:
        fronts.append([individuals[index] for index in current])
        next_front: list[int] = []
        for first_index in current:
            for second_index in dominated[first_index]:
                domination_count[second_index] -= 1
                if domination_count[second_index] == 0:
                    next_front.append(second_index)
        current = next_front
    return fronts


def _environmental_selection(
    population: Sequence[RouteSpeedIndividual], size: int
) -> list[RouteSpeedIndividual]:
    selected: list[RouteSpeedIndividual] = []
    for front in fast_non_dominated_sort(population):
        _assign_crowding(front)
        if len(selected) + len(front) <= size:
            selected.extend(front)
        else:
            selected.extend(
                sorted(front, key=lambda item: item.crowding_distance, reverse=True)[
                    : size - len(selected)
                ]
            )
            break
    return selected


def _assign_rank_and_crowding(population: Sequence[RouteSpeedIndividual]) -> None:
    for rank, front in enumerate(fast_non_dominated_sort(population)):
        for individual in front:
            individual.rank = rank
        _assign_crowding(front)


def _assign_crowding(front: Sequence[RouteSpeedIndividual]) -> None:
    for individual in front:
        individual.crowding_distance = 0.0
    if len(front) <= 2:
        for individual in front:
            individual.crowding_distance = float("inf")
        return
    values = np.array([individual.objectives for individual in front], dtype=float)
    for objective in range(values.shape[1]):
        order = np.argsort(values[:, objective])
        front[order[0]].crowding_distance = float("inf")
        front[order[-1]].crowding_distance = float("inf")
        lower = values[order[0], objective]
        upper = values[order[-1], objective]
        if np.isclose(lower, upper):
            continue
        for position in range(1, len(order) - 1):
            if np.isinf(front[order[position]].crowding_distance):
                continue
            previous_value = values[order[position - 1], objective]
            next_value = values[order[position + 1], objective]
            front[order[position]].crowding_distance += (
                next_value - previous_value
            ) / (upper - lower)


def _tournament(
    population: Sequence[RouteSpeedIndividual], rng: np.random.Generator
) -> RouteSpeedIndividual:
    first = population[int(rng.integers(0, len(population)))]
    second = population[int(rng.integers(0, len(population)))]
    if first.rank < second.rank:
        return first
    if second.rank < first.rank:
        return second
    return first if first.crowding_distance >= second.crowding_distance else second


def _dominates(first: RouteSpeedIndividual, second: RouteSpeedIndividual) -> bool:
    if first.feasible and not second.feasible:
        return True
    if second.feasible and not first.feasible:
        return False
    if not first.feasible and not second.feasible:
        return first.constraint_violation < second.constraint_violation
    if first.objectives is None or second.objectives is None:
        raise ValueError("individuals must be evaluated before sorting")
    return all(a <= b for a, b in zip(first.objectives, second.objectives)) and any(
        a < b for a, b in zip(first.objectives, second.objectives)
    )


def _is_feasible(individual: RouteSpeedIndividual) -> bool:
    return individual.feasible and individual.objectives is not None
