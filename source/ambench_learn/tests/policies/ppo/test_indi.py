# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Physics-independent checks of incremental inversion and timestamp/reset handling."""

import pytest
import torch

from ambench.controllers.utils.indi import IndiTorqueState


def test_indi_uses_matched_applied_torque_and_acceleration():
    state = IndiTorqueState(2, "cpu")
    inertia = torch.diag(torch.tensor([0.1, 0.2, 0.3]))
    omega = torch.zeros(2, 3)
    startup = torch.full((2, 3), 0.1)
    desired = torch.zeros_like(omega)
    torch.testing.assert_close(state.update(omega, startup, desired, startup, inertia, 0), startup)
    dt = 1 / 300
    # Ideal actuator response should cancel itself, leaving no fictitious disturbance.
    omega = startup @ torch.linalg.inv(inertia).T * dt
    result = state.update(omega, startup, desired, startup, inertia, dt)
    beta = -torch.expm1(torch.tensor(-2 * torch.pi * 20 * dt))
    torch.testing.assert_close(result, startup * (1 - beta))
    repeated = state.update(omega + 10, startup, desired + 1, startup, inertia, dt)
    torch.testing.assert_close(repeated, result)
    retained = state.previous_omega[1].clone()
    state.reset(torch.tensor([0]))
    jumped = omega.clone()
    jumped[0] = 100
    result = state.update(jumped, startup, desired, startup, inertia, dt)
    torch.testing.assert_close(result[0], startup[0])
    assert state.measured_acceleration[0].count_nonzero() == 0
    torch.testing.assert_close(state.previous_omega[1], retained)


def test_indi_rejects_constant_unknown_torque_in_simple_rigid_body():
    state = IndiTorqueState(1, "cpu")
    inertia = torch.eye(3) * 0.1
    omega = torch.zeros(1, 3)
    angle = torch.zeros_like(omega)
    applied = torch.zeros_like(omega)
    dt = 1 / 300
    for step in range(900):
        desired = -16 * angle - 6 * omega
        torque = state.update(omega, applied, desired, desired @ inertia.T, inertia, step * dt)
        applied = torque.clamp(-0.3, 0.3)
        disturbance = torch.tensor([[0.1 if step >= 150 else 0, 0, 0]])
        omega += (applied + disturbance) / 0.1 * dt
        angle += omega * dt
        assert torch.isfinite(torque).all()
    assert angle.abs().max() < 0.002
    assert omega.abs().max() < 0.002
    torch.testing.assert_close(applied, torch.tensor([[-0.1, 0, 0]]), atol=0.002, rtol=0)


@pytest.mark.parametrize("cutoff", [0, -1, float("nan"), float("inf")])
def test_indi_rejects_invalid_filter_cutoff(cutoff):
    with pytest.raises(ValueError):
        IndiTorqueState(1, "cpu", cutoff)


def test_indi_feedback_uses_saturated_actuation_without_request_windup():
    state = IndiTorqueState(1, "cpu")
    inertia = torch.eye(3) * 0.1
    omega = torch.zeros(1, 3)
    applied = torch.zeros_like(omega)
    for step in range(100):
        desired = torch.full_like(omega, 1000 if step > 0 else 0)
        request = state.update(omega, applied, desired, desired @ inertia.T, inertia, step / 300)
        applied = request.clamp(-0.2, 0.2)
    request = state.update(omega, applied, torch.zeros_like(omega), torch.zeros_like(omega), inertia, 100 / 300)
    assert request.abs().max() <= 0.201
