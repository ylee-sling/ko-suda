# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
#
# The paired bootstrap follows ylee-sling/chat-VPA (branch e2-qat, commit ad90cc4): chat_vpa/e2_qat_bench.py's
# paired_speedup. Relicensed from GPL-3.0-only to Apache-2.0 for ko-suda by the copyright holder
# (6 December 2026; docs/provenance.md).
"""Bootstrap intervals over units (scripts or prompts), standard library only.

A statistic is a function of a list of units and returns a number or None. ``bootstrap`` resamples the units with
replacement (``resamples`` draws, a seeded ``random.Random``) and reports the point value on all units with the
2.5th and 97.5th percentiles of the draws. Paired comparisons pass units that hold both sides (one unit per
script), so both sides are resampled together.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from typing import Any

__all__ = ["RESAMPLES", "bootstrap", "mean", "ratio_of_sums"]

RESAMPLES = 10_000


def bootstrap[T](units: Sequence[T], statistic: Callable[[Sequence[T]], float | None],
                 resamples: int = RESAMPLES, seed: int = 0) -> dict[str, Any] | None:
    """The statistic on ``units`` and its 95% percentile interval over resampled units; None without a point."""
    if not units:
        return None
    point = statistic(units)
    if point is None:
        return None
    rng = random.Random(seed)
    n = len(units)
    draws = sorted(x for x in (statistic([units[rng.randrange(n)] for _ in range(n)]) for _ in range(resamples))
                   if x is not None)
    if not draws:
        return {"point": point, "low": None, "high": None, "n": n}
    return {"point": point, "low": draws[int(0.025 * (len(draws) - 1))], "high": draws[int(0.975 * (len(draws) - 1))],
            "n": n}


def mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def ratio_of_sums(pairs: Sequence[tuple[float, float]]) -> float | None:
    """Sum of the numerators over the sum of the denominators (a rate over pooled units)."""
    denominator = sum(d for _, d in pairs)
    return sum(n for n, _ in pairs) / denominator if denominator > 0 else None
