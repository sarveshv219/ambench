# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Iteration schedules for the moving-goal training stage."""

from __future__ import annotations

import math


def make_goal_period_curriculum(start_period_s: float, end_period_s: float, iterations: int) -> dict:
    """Describe a linear decrease over a fixed training timeline."""
    if not all(math.isfinite(x) and x > 0 for x in (start_period_s, end_period_s)):
        raise ValueError("Curriculum periods must be positive and finite.")
    if end_period_s > start_period_s:
        raise ValueError("Goal-period curriculum must decrease or hold its period.")
    if iterations < 2:
        raise ValueError("Goal-period curriculum requires at least two iterations.")
    return {
        "type": "linear",
        "start_period_s": float(start_period_s),
        "end_period_s": float(end_period_s),
        "start_iteration": 0,
        "end_iteration": iterations - 1,
    }


def goal_period_at_iteration(schedule: dict, iteration: int) -> float:
    """Return the period at an absolute iteration; hold endpoints outside the ramp."""
    progress = max(
        0.0,
        min(1.0, (iteration - schedule["start_iteration"]) / (schedule["end_iteration"] - schedule["start_iteration"])),
    )
    return schedule["start_period_s"] + progress * (schedule["end_period_s"] - schedule["start_period_s"])
