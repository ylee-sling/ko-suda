# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""The bootstrap (ko_suda/stats.py): its point, its determinism, and its interval against the normal theory."""

from __future__ import annotations

import math
import random

from ko_suda.stats import bootstrap, mean, ratio_of_sums


def test_point_and_determinism() -> None:
    data = [1.0, 2.0, 3.0, 4.0, 10.0]
    first = bootstrap(data, mean, resamples=500, seed=3)
    assert first["point"] == 4.0 and first["n"] == 5 and first["low"] <= 4.0 <= first["high"]
    assert bootstrap(data, mean, resamples=500, seed=3) == first
    assert bootstrap(data, mean, resamples=500, seed=4) != first
    assert bootstrap([], mean) is None
    constant = bootstrap([2.0] * 8, mean, resamples=100)
    assert constant["low"] == constant["high"] == 2.0


def test_statistic_without_a_value() -> None:
    assert bootstrap([1, 2], lambda units: None) is None
    odd = bootstrap([0, 0, 0, 1], lambda units: None if sum(units) == 0 else 1.0, resamples=200)
    assert odd["point"] == 1.0 and odd["low"] == odd["high"] == 1.0        # draws without a value are left out


def test_interval_matches_the_normal_theory() -> None:
    rng = random.Random(0)
    data = [rng.gauss(0.0, 1.0) for _ in range(400)]
    out = bootstrap(data, mean, resamples=4_000, seed=1)
    sd = math.sqrt(sum((x - mean(data)) ** 2 for x in data) / (len(data) - 1))
    half = 1.96 * sd / math.sqrt(len(data))
    assert abs((out["high"] - out["low"]) / 2 - half) < 0.15 * half


def test_ratio_of_sums() -> None:
    assert ratio_of_sums([(1, 2), (3, 2)]) == 1.0
    assert ratio_of_sums([(1, 0)]) is None and ratio_of_sums([]) is None
    paired = bootstrap([(10.0, 2.0), (30.0, 3.0)], ratio_of_sums, resamples=200)
    assert paired["point"] == 8.0 and paired["low"] in (5.0, 8.0, 10.0)
