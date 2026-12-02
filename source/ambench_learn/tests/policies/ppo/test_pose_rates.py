# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Rate measurement frames, timing, quaternion signs, and isolated resets."""

import math

import torch

from ambench.controllers.utils.pose_rates import PoseRateEstimator


def test_known_rotation_joint_motion_and_repeated_read():
    estimate = PoseRateEstimator(1, 2, "cpu")
    start = torch.tensor([[1.0, 0, 0, 0]])
    estimate.update(start, torch.zeros(1, 2), 10000.0)
    assert estimate.angular_velocity_b.count_nonzero() == 0
    angle = 0.02
    current = torch.tensor([[math.cos(angle / 2), 0, 0, math.sin(angle / 2)]])
    joints = torch.tensor([[0.03, -0.02]])
    estimate.update(current, joints, 10000.01)
    torch.testing.assert_close(estimate.angular_velocity_b, torch.tensor([[0.0, 0, 2.0]]))
    torch.testing.assert_close(estimate.joint_velocity, torch.tensor([[3.0, -2.0]]))
    estimate.update(current, joints, 10000.01)
    torch.testing.assert_close(estimate.angular_velocity_b, torch.tensor([[0.0, 0, 2.0]]))
    torch.testing.assert_close(estimate.joint_velocity, torch.tensor([[3.0, -2.0]]))


def test_quaternion_sign_flip_is_not_motion_and_tiny_angles_remain_finite():
    estimate = PoseRateEstimator(1, 0, "cpu")
    q = torch.tensor([[1.0, 0, 0, 0]])
    estimate.update(q, torch.empty(1, 0), 0)
    estimate.update(-q, torch.empty(1, 0), 0.01)
    torch.testing.assert_close(estimate.angular_velocity_b, torch.zeros(1, 3))
    estimate.update(torch.tensor([[1.0, 1e-9, 0, 0]]), torch.empty(1, 0), 0.02)
    torch.testing.assert_close(estimate.angular_velocity_b, torch.tensor([[2e-7, 0, 0]]), atol=1e-10, rtol=1e-5)


def test_rotation_is_in_body_frame_with_nonidentity_initial_attitude():
    estimate = PoseRateEstimator(1, 0, "cpu")
    # Initial 90-degree world yaw, then a 0.02 rad rotation about body X.
    c = math.sqrt(0.5)
    estimate.update(torch.tensor([[c, 0, 0, c]]), torch.empty(1, 0), 0)
    a = 0.01
    estimate.update(
        torch.tensor([[c * math.cos(a), c * math.sin(a), c * math.sin(a), c * math.cos(a)]]),
        torch.empty(1, 0),
        0.01,
    )
    torch.testing.assert_close(estimate.angular_velocity_b, torch.tensor([[2.0, 0, 0]]))


def test_partial_reset_teleport_does_not_spike_or_clear_other_environments():
    estimate = PoseRateEstimator(2, 1, "cpu")
    q = torch.tensor([[1.0, 0, 0, 0], [1.0, 0, 0, 0]])
    estimate.update(q, torch.zeros(2, 1), 0)
    estimate.update(q, torch.tensor([[0.01], [0.02]]), 0.01)
    estimate.reset(torch.tensor([0]))
    torch.testing.assert_close(estimate.joint_velocity, torch.tensor([[0.0], [2.0]]))
    moved = q.clone()
    moved[0] = torch.tensor([0.0, 1.0, 0, 0])
    estimate.update(moved, torch.tensor([[1.5], [0.02]]), 0.01)
    assert estimate.angular_velocity_b[0].count_nonzero() == 0
    torch.testing.assert_close(estimate.joint_velocity, torch.tensor([[0.0], [2.0]]))
    estimate.update(moved, torch.tensor([[1.51], [0.04]]), 0.02)
    torch.testing.assert_close(estimate.joint_velocity, torch.tensor([[1.0], [2.0]]))


def test_variable_sample_intervals_and_input_tensors_are_preserved():
    estimate = PoseRateEstimator(1, 1, "cpu")
    q = torch.tensor([[2.0, 0, 0, 0]])
    original = q.clone()
    estimate.update(q, torch.tensor([[0.0]]), 0)
    estimate.update(q, torch.tensor([[0.03]]), 0.01)
    estimate.update(q, torch.tensor([[0.09]]), 0.03)
    torch.testing.assert_close(estimate.joint_velocity, torch.tensor([[3.0]]))
    torch.testing.assert_close(q, original)
