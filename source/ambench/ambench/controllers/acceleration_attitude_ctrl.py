# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Geometric attitude tracking beneath learned whole-body motion commands."""

from __future__ import annotations

from typing import Literal

import isaaclab.utils.math as math_utils
import torch

from ambench.controllers.controller_cfg import BaseController
from ambench.controllers.utils.control_utils import get_aggregate_physical_parameters


class AccelerationAttitudeController(BaseController):
    """Convert gravity-free world acceleration and yaw into thrust and attitude.

    Body-rate commands are feedforward references expressed in the current body
    frame. This is geometric PD with gyroscopic compensation, not INDI. The base
    class applies the robot's allocation and physical per-rotor thrust limits.
    """

    def __init__(
        self,
        *args,
        attitude_gain: float = 16.0,
        rate_gain: float = 6.0,
        com_force_source: Literal["reference", "body_thrust"] = "body_thrust",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        mass, inertia, gravity = get_aggregate_physical_parameters(self.robot, scene=self.scene)
        self.mass = mass
        self.body_masses = self.robot.data.default_mass.to(self.device)
        self.inertia_matrix = inertia.to(self.device)
        self.gravity = gravity.to(self.device)
        self.base_body_idx = self.robot.find_bodies(self.robot_spec.base_body_name)[0][0]
        self.attitude_gain = attitude_gain
        self.rate_gain = rate_gain
        if com_force_source not in ("reference", "body_thrust"):
            raise ValueError("COM force source must be reference or body_thrust.")
        self.com_force_source = com_force_source
        self.acceleration_w = torch.zeros((self.num_envs, 3), device=self.device)
        self.body_rates = torch.zeros_like(self.acceleration_w)
        self.angular_acceleration_command = torch.zeros_like(self.acceleration_w)
        self.yaw = torch.zeros(self.num_envs, device=self.device)

    def set_command(self, acceleration_w: torch.Tensor, body_rates: torch.Tensor, yaw: torch.Tensor) -> None:
        """Set physical references; acceleration excludes gravity compensation."""
        self.acceleration_w = acceleration_w
        self.body_rates = body_rates
        self.yaw = yaw

    def compute_desired_wrench(self, obs: torch.Tensor) -> torch.Tensor:
        rotation = math_utils.matrix_from_quat(obs[:, 3:7])
        force_w = self.mass * (self.acceleration_w + self.gravity)
        z_desired = math_utils.normalize(force_w)
        heading = torch.stack((self.yaw.cos(), self.yaw.sin(), torch.zeros_like(self.yaw)), dim=-1)
        y_desired = math_utils.normalize(torch.cross(z_desired, heading, dim=-1))
        x_desired = torch.cross(y_desired, z_desired, dim=-1)
        desired = torch.stack((x_desired, y_desired, z_desired), dim=-1)
        error_matrix = desired.transpose(1, 2) @ rotation - rotation.transpose(1, 2) @ desired
        attitude_error = 0.5 * torch.stack(
            (error_matrix[:, 2, 1], error_matrix[:, 0, 2], error_matrix[:, 1, 0]), dim=-1
        )
        omega = obs[:, 10:13]
        angular_acceleration = -self.attitude_gain * attitude_error - self.rate_gain * (omega - self.body_rates)
        self.angular_acceleration_command = angular_acceleration
        torque = angular_acceleration @ self.inertia_matrix.T
        torque += torch.cross(omega, omega @ self.inertia_matrix.T, dim=-1)
        # The applied wrench acts at the base body's COM, while gravity acts on
        # every link. Compensate the current arm-dependent COM offset explicitly.
        body_com_w = self.robot.data.body_com_pos_w
        masses = self.body_masses
        system_com_w = (body_com_w * masses.unsqueeze(-1)).sum(dim=1) / masses.sum(dim=1, keepdim=True)
        offset_b = math_utils.quat_apply_inverse(obs[:, 3:7], system_com_w - body_com_w[:, self.base_body_idx])
        force_b = torch.zeros_like(force_w)
        force_b[:, 2] = (force_w * rotation[:, :, 2]).sum(dim=-1).clamp_min(0.0)
        # Transport the wrench with the force the underactuated base can request,
        # not unreachable lateral force components of the world reference.
        # The legacy source is retained explicitly for Press Button v5 weights.
        com_force_b = (
            force_b if self.com_force_source == "body_thrust" else math_utils.quat_apply_inverse(obs[:, 3:7], force_w)
        )
        torque += torch.cross(offset_b, com_force_b, dim=-1)
        return torch.cat((force_b, torque), dim=-1)

    def reset(self, default_root_state: torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        self.acceleration_w[env_ids] = 0.0
        self.body_rates[env_ids] = 0.0
        self.angular_acceleration_command[env_ids] = 0.0
        self.yaw[env_ids] = 0.0
