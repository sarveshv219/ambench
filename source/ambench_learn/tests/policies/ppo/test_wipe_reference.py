# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Check reference retiming without importing Isaac Lab's task registry."""

import importlib.util
import math
from pathlib import Path

import pytest
import torch


@pytest.fixture
def reference():
    path = (
        Path(__file__).resolve().parents[5]
        / "source/ambench/ambench/tasks/wipe_window/wipe_window_tracking_reference.py"
    )
    spec = importlib.util.spec_from_file_location("wipe_reference_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.wipe_reference


def test_period_scales_velocity_and_acceleration(reference):
    time = torch.linspace(0, 6, 17, dtype=torch.float64)
    phase = torch.full_like(time, 0.4)
    default = reference(time, phase)
    slow = reference(time * 2, phase, 12.0)
    torch.testing.assert_close(default[0], slow[0])
    torch.testing.assert_close(default[1], slow[1] * 2)
    torch.testing.assert_close(default[2], slow[2] * 4)
    torch.testing.assert_close(reference(time + 12, phase, 12.0)[0], reference(time, phase, 12.0)[0])


def test_live_speed_change_preserves_goal_position(reference):
    time = torch.tensor([1.3, 5.2, 17.9], dtype=torch.float64)
    phase = torch.tensor([0.1, 1.7, -0.3], dtype=torch.float64)
    shifted_phase = phase + 2 * math.pi * time * (1 / 6 - 1 / 12)
    old_pos, old_vel, _ = reference(time, phase, 6.0)
    new_pos, new_vel, _ = reference(time, shifted_phase, 12.0)
    torch.testing.assert_close(old_pos, new_pos)
    torch.testing.assert_close(old_vel / 2, new_vel)
    # Default remains exactly the six-second reference used in saved policies.
    torch.testing.assert_close(reference(time, phase)[0], old_pos)


@pytest.mark.parametrize("period", [0.0, -1.0, float("nan"), float("inf")])
def test_rejects_invalid_period(reference, period):
    with pytest.raises(ValueError, match="positive and finite"):
        reference(torch.zeros(1), torch.zeros(1), period)
