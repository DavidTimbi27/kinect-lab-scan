"""Filtros que conservan muestras RGB-D observadas y respetan los huecos."""

import numpy as np
from numpy.typing import NDArray


def temporal_index(samples: NDArray[np.uint16], tolerance_mm: int) -> NDArray:
    """Devuelve el índice de la mediana observada si hay mayoría coherente."""
    if len(samples) == 1:
        return np.where(samples[0] > 0, 0, -1)
    counts = np.count_nonzero(samples, axis=0)
    upper = samples.astype(np.int32)
    upper[samples == 0] = 65536
    rank = np.maximum(counts - 1, 0) // 2
    ordered = np.sort(upper, axis=0)
    median = np.take_along_axis(ordered, rank[None], axis=0)
    delta = np.abs(upper - median)
    inlier = (samples != 0) & (delta <= tolerance_mm)
    cost = np.where(inlier, delta, 65537)
    consensus = np.count_nonzero(inlier, axis=0) > counts // 2
    return np.where(consensus, cost.argmin(axis=0), -1)


def spatial_depth(mm: NDArray[np.uint16], median_mm: int, gradient_mm: int) -> NDArray[np.uint16]:
    """Rechaza mediciones aisladas con un criterio mediano o de discontinuidad.

    Conserva la muestra central si tiene soporte local. Los vecinos inválidos
    no votan y los huecos se conservan, incluidos los de sombra del proyector.
    """
    if not (median_mm or gradient_mm):
        return mm
    height, width = mm.shape
    padded = np.pad(mm, 1)
    neighbors = np.stack([
        padded[y:y+height, x:x+width]
        for y in range(3) for x in range(3) if (y, x) != (1, 1)
    ]).astype(np.int32)
    valid = neighbors > 0
    delta = np.abs(neighbors - mm)
    count = valid.sum(axis=0)
    reject = np.zeros(mm.shape, dtype=bool)
    if median_mm:
        rank = np.maximum(count - 1, 0) // 2
        ordered = np.sort(np.where(valid, neighbors, 65536), axis=0)
        median = np.take_along_axis(ordered, rank[None], axis=0)[0]
        support = np.count_nonzero(valid & (delta <= median_mm), axis=0)
        reject |= (count >= 3) & (np.abs(median - mm) > median_mm) & (support < 2)
    if gradient_mm:
        discontinuity = np.any(valid & (delta >= gradient_mm), axis=0)
        support_mm = median_mm or max(1, gradient_mm // 3)
        support = np.count_nonzero(valid & (delta <= support_mm), axis=0)
        reject |= (count >= 3) & discontinuity & (support < 2)
    return np.where(reject, 0, mm).astype(np.uint16)
