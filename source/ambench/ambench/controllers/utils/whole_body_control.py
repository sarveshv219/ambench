# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Tensor-only command scaling shared by whole-body control and observations."""

from __future__ import annotations

import math

import torch

ACCELERATION_LIMITS = (4.0, 4.0, 3.0)
BODY_RATE_LIMIT = 1.0
YAW_LIMIT = 0.35
YAW_TARGET_RATE_LIMIT = 0.5
ARM_TARGET_RATE_LIMIT = 1.0
ARM_ANGLE_LIMIT = math.pi / 2


def arm_target_bounds(soft_limits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Intersect physical joint limits with the policy's commanded angle range."""
    lower = soft_limits[..., 0].clamp_min(-ARM_ANGLE_LIMIT)
    upper = soft_limits[..., 1].clamp_max(ARM_ANGLE_LIMIT)
    if (lower >= upper).any():
        raise ValueError("Arm soft limits must overlap the whole-body policy's angle range.")
    return lower, upper


def whole_body_targets(
    actions: torch.Tensor, soft_limits: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map normalized motion/joint actions, excluding gripper, to physical units."""
    if actions.ndim != 2 or actions.shape[-1] != 7 + soft_limits.shape[-2]:
        raise ValueError("Whole-body action dimensions must match 7 motion commands and the arm joints.")
    normalized = actions.clamp(-1.0, 1.0)
    lower, upper = arm_target_bounds(soft_limits)
    return (
        normalized[:, :3] * actions.new_tensor(ACCELERATION_LIMITS),
        normalized[:, 3:6] * BODY_RATE_LIMIT,
        normalized[:, 6] * YAW_LIMIT,
        0.5 * (lower + upper) + normalized[:, 7:] * 0.5 * (upper - lower),
    )


def limit_whole_body_actions(
    actions: torch.Tensor, previous: torch.Tensor, soft_limits: torch.Tensor, dt: float
) -> torch.Tensor:
    """Slew-limit heading and joint references in physical units, excluding gripper.

    Acceleration and body-rate feedforward retain their original amplitude bounds.
    The returned normalized commands are the limiter state for the next substep.
    """
    if actions.ndim != 2 or actions.shape != previous.shape or actions.shape[-1] != 7 + soft_limits.shape[-2]:
        raise ValueError("Whole-body actions and previous commands must have matching motion/joint dimensions.")
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("Command timestep must be positive and finite.")
    lower, upper = arm_target_bounds(soft_limits)
    limited = actions.clamp(-1.0, 1.0)
    yaw_delta = YAW_TARGET_RATE_LIMIT * dt / YAW_LIMIT
    limited[:, 6] = previous[:, 6] + (limited[:, 6] - previous[:, 6]).clamp(-yaw_delta, yaw_delta)
    joint_delta = 2.0 * ARM_TARGET_RATE_LIMIT * dt / (upper - lower)
    limited[:, 7:] = previous[:, 7:] + (limited[:, 7:] - previous[:, 7:]).clamp(-joint_delta, joint_delta)
    return limited
