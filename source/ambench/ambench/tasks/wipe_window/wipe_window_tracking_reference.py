# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Tensor-only reference for the non-contact wipe tracking learning stage."""

from __future__ import annotations

import math

import torch

PERIOD_S = 6.0
STANDOFF_M = 0.6
AMPLITUDE_Y_M = 0.15
AMPLITUDE_Z_M = 0.10
POSITION_TOLERANCE_M = 0.05
ORIENTATION_TOLERANCE_RAD = 0.3
SUCCESS_FRACTION = 0.8


def wipe_reference(
    time_s: torch.Tensor, phase: torch.Tensor, period_s: float = PERIOD_S
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return window-local position, velocity and acceleration of a figure eight.

    A stand-off plane keeps the EE-link reference clear of the window. This
    reference does not represent sponge contact or stain-removal progress.
    """
    if not math.isfinite(period_s) or period_s <= 0:
        raise ValueError("Reference period must be positive and finite.")
    omega = 2.0 * math.pi / period_s
    angle = omega * time_s + phase
    position = torch.stack(
        (torch.full_like(angle, -STANDOFF_M), AMPLITUDE_Y_M * angle.sin(), AMPLITUDE_Z_M * (2 * angle).sin()), dim=-1
    )
    velocity = torch.stack(
        (torch.zeros_like(angle), AMPLITUDE_Y_M * omega * angle.cos(), 2 * AMPLITUDE_Z_M * omega * (2 * angle).cos()),
        dim=-1,
    )
    acceleration = torch.stack(
        (
            torch.zeros_like(angle),
            -AMPLITUDE_Y_M * omega**2 * angle.sin(),
            -4 * AMPLITUDE_Z_M * omega**2 * (2 * angle).sin(),
        ),
        dim=-1,
    )
    return position, velocity, acceleration
