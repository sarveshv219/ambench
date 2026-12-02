# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Opt-in rollout clock, phase continuity and reset checks in Isaac Lab."""

import os
import subprocess
import sys
import traceback
from pathlib import Path

import pytest


@pytest.mark.skipif(os.environ.get("AMBENCH_RUN_SIM_TESTS") != "1", reason="Requires Isaac Sim")
def test_goal_period_curriculum_rollout_clock(tmp_path):
    result = tmp_path / "passed"
    subprocess.run([sys.executable, __file__, str(result)], check=True, timeout=120)
    assert result.read_text() == "passed\n"


def run_sim_check(result: Path) -> None:
    import torch
    from isaaclab.app import AppLauncher

    device = os.environ.get("AMBENCH_SIM_TEST_DEVICE", "cuda:0")
    launcher = AppLauncher(headless=True, device=device)
    env = None
    try:
        from ambench_learn.policies.ppo.curriculum import (
            goal_period_at_iteration,
            make_goal_period_curriculum,
        )
        from ambench_learn.policies.ppo.runtime import PPOVecEnv, make_env

        env = PPOVecEnv(
            make_env(
                num_envs=2,
                device=device,
                seed=42,
                episode_length_s=20,
                embodiment="ua_quad",
                scenario="wipe_window_tracking",
                requested_history=True,
                attitude_controller="indi",
                reference_mode="trajectory",
                reference_period_s=30,
            )
        )
        task = env.unwrapped
        schedule = make_goal_period_curriculum(30, 15, 5)
        with torch.inference_mode():
            env.reset()
            env.configure_goal_period_curriculum(schedule, start_iteration=0, rollout_steps=4)
            actions = torch.zeros((2, 11), device=device)
            for step in range(20):
                _, _, _, extras = env.step(actions)
                expected = goal_period_at_iteration(schedule, step // 4)
                assert task.cfg.reference_period_s == expected
                assert abs(extras["log"]["Curriculum/goal_period_s"].item() - expected) < 1e-5
            before = task._goal_pose()[0].clone()
            task.set_reference_period(30)
            torch.testing.assert_close(task._goal_pose()[0], before, atol=1e-5, rtol=0)
            # A new runner starting from checkpoint iteration 1 continues at 2.
            env.configure_goal_period_curriculum(schedule, start_iteration=2, rollout_steps=4)
            assert task.cfg.reference_period_s == 22.5
            torch.testing.assert_close(task._goal_pose()[0], before, atol=1e-5, rtol=0)
            task._reset_idx(torch.tensor([0], device=device))
            assert task.cfg.reference_period_s == 22.5
            for step in range(8):
                _, _, _, extras = env.step(actions)
                expected = goal_period_at_iteration(schedule, 2 + step // 4)
                assert abs(extras["log"]["Curriculum/goal_period_s"].item() - expected) < 1e-5
            assert task.cfg.reference_period_s == 18.75
        result.write_text("passed\n")
        print("GOAL_PERIOD_CURRICULUM_SIM_PASS", flush=True)
    except BaseException:
        traceback.print_exc()
        launcher.app.app.post_quit(1)
        raise
    finally:
        if env is not None:
            env.close()
        launcher.app.close()


if __name__ == "__main__":
    run_sim_check(Path(sys.argv[1]))
