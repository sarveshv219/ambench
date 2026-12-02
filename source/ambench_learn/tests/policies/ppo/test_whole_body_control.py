# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Check physical command bounds without starting Isaac Sim."""

import math

import pytest
import torch

from ambench.controllers.utils.whole_body_control import (
    ARM_TARGET_RATE_LIMIT,
    YAW_LIMIT,
    YAW_TARGET_RATE_LIMIT,
    arm_target_bounds,
    limit_whole_body_actions,
    whole_body_targets,
)


def test_zero_command_has_no_gravity_added_and_respects_asymmetric_joint_limits():
    limits = torch.tensor([[[-2.0, 2.0], [-0.5, 1.0]]])
    acceleration, rates, yaw, joints = whole_body_targets(torch.zeros(1, 9), limits)
    torch.testing.assert_close(acceleration, torch.zeros(1, 3))
    torch.testing.assert_close(rates, torch.zeros(1, 3))
    torch.testing.assert_close(yaw, torch.zeros(1))
    torch.testing.assert_close(joints, torch.tensor([[0.0, 0.25]]))


def test_large_commands_clip_in_physical_units_without_mutating_policy_actions():
    actions = torch.tensor([[2.0, -2.0, 2.0, 2.0, -2.0, 2.0, -2.0, 2.0, -2.0]])
    original = actions.clone()
    limits = torch.tensor([[[-2.0, 2.0], [-0.5, 1.0]]])
    acceleration, rates, yaw, joints = whole_body_targets(actions, limits)
    torch.testing.assert_close(acceleration, torch.tensor([[4.0, -4.0, 3.0]]))
    torch.testing.assert_close(rates, torch.tensor([[1.0, -1.0, 1.0]]))
    torch.testing.assert_close(yaw, torch.tensor([-YAW_LIMIT]))
    torch.testing.assert_close(joints, torch.tensor([[math.pi / 2, -0.5]]))
    torch.testing.assert_close(actions, original)


def test_mismatched_dimensions_and_unreachable_joint_ranges_are_rejected():
    with pytest.raises(ValueError, match="dimensions"):
        whole_body_targets(torch.zeros(1, 3), torch.tensor([[[-1.0, 1.0]]]))
    with pytest.raises(ValueError, match="overlap"):
        arm_target_bounds(torch.tensor([[[2.0, 3.0]]]))


def test_slew_limits_hold_in_physical_units_for_asymmetric_ranges_and_reversals():
    limits = torch.tensor([[[-2.0, 2.0], [-0.5, 1.0]]])
    previous = torch.zeros(1, 9)
    dt = 1 / 300
    for sign in (1.0, -1.0):
        requested = torch.full((1, 9), 2 * sign)
        original = requested.clone()
        before = previous.clone()
        applied = limit_whole_body_actions(requested, previous, limits, dt)
        _, _, old_yaw, old_joints = whole_body_targets(before, limits)
        _, _, yaw, joints = whole_body_targets(applied, limits)
        torch.testing.assert_close(yaw - old_yaw, torch.tensor([sign * YAW_TARGET_RATE_LIMIT * dt]))
        torch.testing.assert_close(joints - old_joints, torch.full((1, 2), sign * ARM_TARGET_RATE_LIMIT * dt))
        torch.testing.assert_close(applied[:, :6], torch.full((1, 6), sign))
        torch.testing.assert_close(requested, original)
        torch.testing.assert_close(previous, before)
        previous = applied


def test_limiter_timing_is_independent_of_substep_size_and_reaches_targets():
    limits = torch.tensor([[[-2.0, 2.0]]])
    target = torch.ones(1, 8)
    results = []
    for hz in (150, 300):
        previous = torch.zeros_like(target)
        for _ in range(hz * 2):
            previous = limit_whole_body_actions(target, previous, limits, 1 / hz)
        torch.testing.assert_close(previous, target)
        held = limit_whole_body_actions(target, previous, limits, 1 / hz)
        torch.testing.assert_close(held, target)
        results.append(previous)
    torch.testing.assert_close(*results)


@pytest.mark.parametrize("dt", [0.0, -1.0, float("nan"), float("inf")])
def test_limiter_rejects_invalid_timestep(dt):
    with pytest.raises(ValueError, match="timestep"):
        limit_whole_body_actions(torch.zeros(1, 8), torch.zeros(1, 8), torch.tensor([[[-1.0, 1.0]]]), dt)
