# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Pose-consistent angular and bounded-joint velocity measurements."""

from __future__ import annotations

import torch


class PoseRateEstimator:
    """Backward differences with per-environment reset and sample timestamps.

    Quaternions are WXYZ body-to-world rotations. Angular velocity is expressed
    in the body frame using the shortest relative rotation. Joint coordinates
    must be continuous bounded coordinates, not wrapped encoder angles.
    Repeated reads at one simulation time preserve the last measurement.
    """

    def __init__(self, num_envs: int, num_joints: int, device: str | torch.device) -> None:
        self.angular_velocity_b = torch.zeros((num_envs, 3), device=device)
        self.joint_velocity = torch.zeros((num_envs, num_joints), device=device)
        self.previous_quaternion = torch.zeros((num_envs, 4), device=device)
        self.previous_quaternion[:, 0] = 1
        self.previous_joint_position = torch.zeros_like(self.joint_velocity)
        self.previous_time = torch.zeros(num_envs, dtype=torch.float64, device=device)
        self.initialized = torch.zeros(num_envs, dtype=torch.bool, device=device)

    def reset(self, env_ids: torch.Tensor) -> None:
        """Clear only reset environments; their next pose seeds the history."""
        self.initialized[env_ids] = False
        self.angular_velocity_b[env_ids] = 0
        self.joint_velocity[env_ids] = 0

    def update(self, quaternion: torch.Tensor, joint_position: torch.Tensor, time_s: float) -> None:
        """Sample once per physical instant, without consuming repeated reads."""
        elapsed = time_s - self.previous_time
        advance = ~self.initialized | (elapsed > 0)
        measured = self.initialized & (elapsed > 0)
        dt = elapsed.clamp_min(1e-12).to(quaternion.dtype).unsqueeze(-1)
        # conjugate(previous) * current, without an Isaac Sim dependency.
        current = torch.nn.functional.normalize(quaternion, dim=-1)
        previous = self.previous_quaternion
        real = (previous * current).sum(dim=-1, keepdim=True)
        imag = previous[:, :1] * current[:, 1:] - current[:, :1] * previous[:, 1:]
        imag -= torch.cross(previous[:, 1:], current[:, 1:], dim=-1)
        imag = torch.where(real < 0, -imag, imag)
        sine = imag.norm(dim=-1, keepdim=True)
        angle = 2 * torch.atan2(sine, real.abs())
        scale = torch.where(sine > 1e-7, angle / sine.clamp_min(1e-12), 2.0)
        angular = imag * scale / dt
        joints = (joint_position - self.previous_joint_position) / dt
        self.angular_velocity_b = torch.where(measured[:, None], angular, self.angular_velocity_b)
        self.joint_velocity = torch.where(measured[:, None], joints, self.joint_velocity)
        self.previous_quaternion = torch.where(advance[:, None], current, previous)
        self.previous_joint_position = torch.where(advance[:, None], joint_position, self.previous_joint_position)
        self.previous_time = torch.where(advance, time_s, self.previous_time)
        self.initialized |= advance
