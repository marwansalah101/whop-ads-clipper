"""Audio energy analysis helpers."""
from __future__ import annotations

import numpy as np


def to_db(rms: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(rms, 1e-5))


def zscore(x: np.ndarray) -> np.ndarray:
    if len(x) == 0:
        return x
    sd = float(np.std(x))
    if sd < 1e-9:
        return np.zeros_like(x)
    return (x - float(np.mean(x))) / sd


def smooth(x: np.ndarray, width: int) -> np.ndarray:
    if width <= 1 or len(x) == 0:
        return x.astype(np.float64)
    k = np.ones(width) / width
    return np.convolve(x, k, mode="same")


def find_peaks(series: np.ndarray, hop_s: float, min_distance_s: float, top_k: int, min_value: float = -np.inf) -> list[tuple[float, float]]:
    """Greedy non-maximum suppression peak picking.

    Returns ``[(time_s, value), ...]`` sorted by value descending.
    """
    if len(series) == 0:
        return []
    order = np.argsort(-series)
    min_dist = max(1, int(round(min_distance_s / hop_s)))
    taken: list[int] = []
    for idx in order:
        if series[idx] < min_value:
            break
        if all(abs(int(idx) - t) >= min_dist for t in taken):
            taken.append(int(idx))
            if len(taken) >= top_k:
                break
    return [((i + 0.5) * hop_s, float(series[i])) for i in taken]
