"""Multi-objective metrics used by the week-two baseline experiments."""

from __future__ import annotations

from typing import Iterable

import numpy as np


def hypervolume(points: np.ndarray, reference: np.ndarray) -> float:
    """Compute dominated hypervolume for minimization objectives in 3D."""
    points = _as_points(points)
    reference = np.asarray(reference, dtype=float)
    if reference.shape != (3,):
        raise ValueError("the current hypervolume implementation expects three objectives")
    if points.size == 0:
        return 0.0
    points = points[np.all(points <= reference, axis=1)]
    if points.size == 0:
        return 0.0
    points = _nondominated_points(points)
    x_values = np.unique(np.concatenate((points[:, 0], [reference[0]])))
    volume = 0.0
    for left, right in zip(x_values[:-1], x_values[1:]):
        if right <= left:
            continue
        active = points[points[:, 0] <= left]
        volume += (right - left) * _union_area_2d(active[:, 1:], reference[1:])
    return float(volume)


def igd_plus(approximation: np.ndarray, reference_front: np.ndarray) -> float:
    """Compute IGD+ for minimization objectives."""
    approximation = _as_points(approximation)
    reference_front = _as_points(reference_front)
    if approximation.size == 0 or reference_front.size == 0:
        return float("inf")
    distances = []
    for reference in reference_front:
        positive_difference = np.maximum(approximation - reference, 0.0)
        distances.append(np.min(np.linalg.norm(positive_difference, axis=1)))
    return float(np.mean(distances))


def nondominated_mask(points: np.ndarray) -> np.ndarray:
    points = _as_points(points)
    mask = np.ones(len(points), dtype=bool)
    for index, point in enumerate(points):
        if not mask[index]:
            continue
        dominates = np.all(points <= point, axis=1) & np.any(points < point, axis=1)
        dominates[index] = False
        if np.any(dominates):
            mask[index] = False
    return mask


def _as_points(points: np.ndarray | Iterable[Iterable[float]]) -> np.ndarray:
    array = np.asarray(points, dtype=float)
    if array.size == 0:
        return np.empty((0, 3), dtype=float)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError("objective points must have shape (n, 3)")
    return array


def _nondominated_points(points: np.ndarray) -> np.ndarray:
    return points[nondominated_mask(points)]


def _union_area_2d(points: np.ndarray, reference: np.ndarray) -> float:
    if points.size == 0:
        return 0.0
    points = points[np.all(points <= reference, axis=1)]
    if points.size == 0:
        return 0.0
    y_values = np.unique(np.concatenate((points[:, 0], [reference[0]])))
    area = 0.0
    for lower, upper in zip(y_values[:-1], y_values[1:]):
        if upper <= lower:
            continue
        active = points[points[:, 0] <= lower]
        if active.size:
            minimum_z = np.min(active[:, 1])
            area += (upper - lower) * max(0.0, reference[1] - minimum_z)
    return float(area)
