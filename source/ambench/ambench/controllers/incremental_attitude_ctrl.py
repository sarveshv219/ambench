# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Torque-space INDI below the shared acceleration/attitude reference controller."""

from __future__ import annotations

import torch

from ambench.controllers.acceleration_attitude_ctrl import (
    AccelerationAttitudeController,
)
from ambench.controllers.utils.indi import IndiTorqueState


class IncrementalAttitudeController(AccelerationAttitudeController):
    """Use measured angular acceleration to correct the allocated torque request.

    The outer acceleration/yaw/body-rate interface and force reference match
    AccelerationAttitudeController. Its nominal torque seeds INDI after reset;
    subsequent steps use previous post-allocation torque and matched filters.
    This fixed-effectiveness torque-space variant does not model rotor-speed
    dynamics, adapt effectiveness online, or implement translational INDI.
    """

    def __init__(self, *args, filter_cutoff_hz: float = 20.0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.enable_aerodynamic_effects:
            raise ValueError("Torque-space INDI currently requires aerodynamic effects disabled.")
        self.indi = IndiTorqueState(self.num_envs, self.device, filter_cutoff_hz)

    def compute_desired_wrench(self, obs: torch.Tensor) -> torch.Tensor:
        nominal = super().compute_desired_wrench(obs)
        applied_torque = torch.zeros_like(nominal[:, 3:])
        if self.last_output is not None:
            applied_torque = self.last_output.final_wrench_b[:, 3:]
        torque = self.indi.update(
            obs[:, 10:13],
            applied_torque,
            self.angular_acceleration_command,
            nominal[:, 3:],
            self.inertia_matrix,
            self.scene.sim.current_time,
        )
        return torch.cat((nominal[:, :3], torque), dim=-1)

    def reset(self, default_root_state: torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
        super().reset(default_root_state, env_ids)
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        self.indi.reset(env_ids)
