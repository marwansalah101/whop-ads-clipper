"""Source-range overlap rules shared by variant generation and dedupe.

Two clips of the same source with the same edit style are duplicates when they
start within ``min_start_shift_s`` of each other, or when their overlap covers
more than ``max_range_overlap`` of the shorter clip.  Clips that differ in edit
style are allowed to share a range (that is what a style variant is).
"""
from __future__ import annotations


def overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def overlap_frac(a0: float, a1: float, b0: float, b1: float) -> float:
    shortest = min(a1 - a0, b1 - b0)
    if shortest <= 0:
        return 0.0
    return overlap(a0, a1, b0, b1) / shortest


def range_duplicate(a0: float, a1: float, b0: float, b1: float, min_start_shift_s: float, max_overlap: float) -> bool:
    if overlap(a0, a1, b0, b1) <= 0:
        return False
    if abs(a0 - b0) < min_start_shift_s:
        return True
    return overlap_frac(a0, a1, b0, b1) > max_overlap
