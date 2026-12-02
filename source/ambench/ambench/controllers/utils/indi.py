# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Timestamped torque-space incremental inversion with matched feedback filters."""

from __future__ import annotations

import math

import torch


class IndiTorqueState:
    """Invert angular-acceleration error around filtered applied actuator torque.

    Applied torque is from the previous physical interval, after allocation and
    saturation. It must not include an unknown external disturbance. Rate and
    torque differences use body-frame components. Both feedback signals use the
    same first-order filter. The nominal inertia is the fixed effectiveness
    approximation; this class does not adapt it online.
    """

    def __init__(self, num_envs: int, device: str | torch.device, cutoff_hz: float = 20.0) -> None:
        if not math.isfinite(cutoff_hz) or cutoff_hz <= 0:
            raise ValueError("INDI filter cutoff must be finite and positive.")
        self.cutoff_hz = cutoff_hz
        self.previous_omega = torch.zeros((num_envs, 3), device=device)
        self.previous_time = torch.zeros(num_envs, dtype=torch.float64, device=device)
        self.initialized = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.measured_acceleration = torch.zeros_like(self.previous_omega)
        self.filtered_acceleration = torch.zeros_like(self.previous_omega)
        self.filtered_torque = torch.zeros_like(self.previous_omega)
        self.requested_torque = torch.zeros_like(self.previous_omega)

    def reset(self, env_ids: torch.Tensor) -> None:
        """Clear history only for the reset environments; next measurement seeds it."""
        self.initialized[env_ids] = False
        self.previous_omega[env_ids] = 0
        self.measured_acceleration[env_ids] = 0
        self.filtered_acceleration[env_ids] = 0
        self.filtered_torque[env_ids] = 0
        self.requested_torque[env_ids] = 0

    def update(
        self,
        omega_b: torch.Tensor,
        applied_torque_b: torch.Tensor,
        desired_acceleration_b: torch.Tensor,
        startup_torque_b: torch.Tensor,
        inertia: torch.Tensor,
        time_s: float,
    ) -> torch.Tensor:
        """Update once per physics timestamp, reseeding nominal control after reset.

        Repeated calls at one timestamp return the previous request without
        advancing feedback history. Clock/pose discontinuities require reset.
        """
        if not math.isfinite(time_s):
            raise ValueError("INDI measurement time must be finite.")
        elapsed = time_s - self.previous_time
        measured = self.initialized & (elapsed > 0)
        first = ~self.initialized
        advance = first | measured
        dt = elapsed.clamp_min(1e-12).to(omega_b.dtype).unsqueeze(-1)
        alpha = (omega_b - self.previous_omega) / dt
        beta = -torch.expm1(-2 * math.pi * self.cutoff_hz * dt)
        filtered_alpha = self.filtered_acceleration + beta * (alpha - self.filtered_acceleration)
        filtered_torque = self.filtered_torque + beta * (applied_torque_b - self.filtered_torque)
        request = filtered_torque + (desired_acceleration_b - filtered_alpha) @ inertia.T
        self.measured_acceleration = torch.where(measured[:, None], alpha, self.measured_acceleration)
        self.filtered_acceleration = torch.where(measured[:, None], filtered_alpha, self.filtered_acceleration)
        self.filtered_torque = torch.where(
            first[:, None],
            startup_torque_b,
            torch.where(measured[:, None], filtered_torque, self.filtered_torque),
        )
        self.requested_torque = torch.where(
            first[:, None],
            startup_torque_b,
            torch.where(measured[:, None], request, self.requested_torque),
        )
        self.previous_omega = torch.where(advance[:, None], omega_b, self.previous_omega)
        self.previous_time = torch.where(advance, time_s, self.previous_time)
        self.initialized |= advance
        return self.requested_torque
