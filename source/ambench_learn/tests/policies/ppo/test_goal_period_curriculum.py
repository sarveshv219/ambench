# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Check curriculum timelines, compatibility and checkpoint evaluation periods."""

import json

import pytest
import torch

from ambench_learn.policies.ppo.curriculum import (
    goal_period_at_iteration,
    make_goal_period_curriculum,
)
from ambench_learn.policies.ppo.interface import load_run_config, policy_interface


def test_linear_endpoints_midpoint_and_hold():
    schedule = make_goal_period_curriculum(30, 15, 3001)
    assert [goal_period_at_iteration(schedule, i) for i in (-1, 0, 1500, 3000, 4000)] == [30, 30, 22.5, 15, 15]


def test_resume_uses_absolute_iteration_without_restarting_ramp():
    schedule = make_goal_period_curriculum(30, 15, 3000)
    uninterrupted = [goal_period_at_iteration(schedule, i) for i in range(1000, 1010)]
    resumed = [goal_period_at_iteration(schedule, 1000 + i) for i in range(10)]
    assert resumed == uninterrupted
    assert resumed[0] < 30


@pytest.mark.parametrize(
    "start,end,iterations",
    [(0, 15, 20), (30, -1, 20), (15, 30, 20), (30, float("nan"), 20), (float("inf"), 15, 20), (30, 15, 1)],
)
def test_rejects_invalid_curriculum(start, end, iterations):
    with pytest.raises(ValueError):
        make_goal_period_curriculum(start, end, iterations)


def test_checkpoint_evaluation_restores_its_period(tmp_path):
    schedule = make_goal_period_curriculum(30, 15, 101)
    interface = policy_interface(
        "ua_quad",
        "wipe_window_tracking",
        reference_mode="trajectory",
        attitude_controller="indi",
        requested_history=True,
        goal_period_curriculum=schedule,
    )
    checkpoint = tmp_path / "model_50.pt"
    torch.save({"iter": 50}, checkpoint)
    (tmp_path / "run.json").write_text(json.dumps({"interface": interface}))
    config = load_run_config(checkpoint)
    assert config["evaluation_goal_period_s"] == 22.5
    assert config["interface"]["reference"]["period_curriculum"] == schedule
    assert config["interface"]["action_dim"] == 11
    assert config["interface"]["observation_dim"] == 65
    torch.save({"iter": 200}, checkpoint)
    assert load_run_config(checkpoint)["evaluation_goal_period_s"] == 15


def test_rejects_curriculum_on_stationary_reference():
    with pytest.raises(ValueError, match="requires trajectory"):
        policy_interface(
            "ua_quad", "wipe_window_tracking", goal_period_curriculum=make_goal_period_curriculum(30, 15, 20)
        )


def test_rejects_unsupported_timeline():
    schedule = make_goal_period_curriculum(30, 15, 20)
    schedule["start_iteration"] = 5
    with pytest.raises(ValueError, match="Unsupported"):
        policy_interface(
            "ua_quad", "wipe_window_tracking", reference_mode="trajectory", goal_period_curriculum=schedule
        )
