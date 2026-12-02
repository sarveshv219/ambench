# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Opt-in simulator check: AMBENCH_RUN_SIM_TESTS=1 python -m pytest <this-file> -s."""

import os
import subprocess
import sys
import traceback
from pathlib import Path

import pytest
import torch


@pytest.mark.skipif(os.environ.get("AMBENCH_RUN_SIM_TESTS") != "1", reason="Requires a free Isaac Sim GPU")
def test_whole_body_geometry_rewards_commands_and_automatic_reset(tmp_path):
    # Kit shutdown may exit Python directly. Keep pytest in the parent process
    # and require a success marker written after all simulator assertions.
    result = tmp_path / "sim_check_passed"
    subprocess.run([sys.executable, __file__, str(result)], check=True, timeout=120)
    assert result.read_text() == "passed\n"


def run_sim_check(result: Path) -> None:
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(headless=True, device="cuda:0")
    env = None
    try:
        import isaaclab.utils.math as math_utils

        from ambench_learn.policies.ppo.runtime import PressButtonPPOVecEnv, make_env

        env = PressButtonPPOVecEnv(
            make_env(num_envs=4, device="cuda:0", seed=0, episode_length_s=20, embodiment="ua_quad")
        )
        task = env.unwrapped
        obs, _ = env.reset()
        assert obs["policy"].shape == (4, 55)
        assert env.num_actions == 11 and task.control_pipeline.ik_controller is None
        assert task.step_dt == pytest.approx(1 / 150)
        base = task.robot.data.body_link_state_w[:, task.base_link_idx]
        ee = task.robot.data.body_link_state_w[:, task.ee_link_idx]
        goal, _ = task._goal_pose()
        torch.testing.assert_close(
            obs["policy"][:, 19:22], math_utils.quat_apply_inverse(base[:, 3:7], goal - base[:, :3])
        )
        torch.testing.assert_close(obs["policy"][:, 22:25], math_utils.quat_apply_inverse(ee[:, 3:7], goal - ee[:, :3]))

        # Check reward ordering at identical physical states, without reset jumps.
        task._get_dones()
        original_goal = task._goal_pose
        task._goal_pose = lambda: (ee[:, :3].clone(), ee[:, 3:7].clone())
        perfect = task._get_rewards().clone()
        assert task.extras["log"]["Reward/position"].item() == pytest.approx(4 / 150)
        assert task.extras["log"]["Reward/orientation"].item() == pytest.approx(1 / 150)
        task._goal_pose = lambda: (ee[:, :3] + ee.new_tensor((1.0, 0.0, 0.0)), ee[:, 3:7].clone())
        farther = task._get_rewards().clone()
        assert (perfect > farther).all()
        task.previous_actions.fill_(1.0)
        rougher = task._get_rewards().clone()
        assert (farther > rougher).all()
        task._goal_pose = original_goal
        env.reset()

        # Clipping changes neither the caller's actions nor the policy dimensions.
        actions = torch.full((4, 11), 2.0, device=env.device)
        original_actions = actions.clone()
        observations, reward, _, extras = env.step(actions)
        torch.testing.assert_close(actions, original_actions)
        assert torch.isfinite(observations["policy"]).all() and torch.isfinite(reward).all()
        torch.testing.assert_close(task.controller.acceleration_w, actions.new_tensor((4.0, 4.0, 3.0)).repeat(4, 1))
        assert (task.control_output.motor_thrusts >= 0).all() and (task.control_output.motor_thrusts <= 23).all()
        assert extras["log"]["Control/action_clip_fraction"].item() == 1.0
        # Limiting runs twice per policy step; the total physical change must
        # still equal the policy dt times the configured maximum target speed.
        assert task.controller.yaw.abs().max().item() <= 0.5 * task.step_dt + 1e-6
        assert task.arm_targets.abs().max().item() <= task.step_dt + 1e-6
        assert extras["log"]["Control/command_rate_limit_fraction"].item() > 0.0
        torch.testing.assert_close(observations["policy"][:, 33:44], task.control_pipeline.applied_actions)
        saved = task.actions[1].clone()
        saved_applied = task.control_pipeline.applied_actions[1].clone()
        task._reset_idx(torch.tensor([0], device=env.device))
        assert task.actions[0].count_nonzero() == 0 and task.previous_actions[0].count_nonzero() == 0
        assert task.control_pipeline.applied_actions[0].count_nonzero() == 0
        torch.testing.assert_close(task.actions[1], saved)
        torch.testing.assert_close(task.control_pipeline.applied_actions[1], saved_applied)

        # A true failure survives automatic reset, while action history is cleared.
        env.reset()
        pose = task.robot.data.root_state_w[:1, :7].clone()
        pose[:, 0] = task.scene.env_origins[0, 0] + 5.0
        task.robot.write_root_pose_to_sim(pose, env_ids=torch.tensor([0], device=env.device))
        observations, _, done, extras = env.step(torch.zeros((4, 11), device=env.device))
        assert done[0] and extras["crash"][0] and extras["out_of_bounds"][0]
        assert not extras["success"][0]
        assert observations["policy"][0, 33:44].count_nonzero() == 0
        assert task.previous_actions[0].count_nonzero() == 0
        logs = extras["log"]
        components = sum(value for name, value in logs.items() if name.startswith("Reward/") and name != "Reward/total")
        torch.testing.assert_close(logs["Reward/total"], components)
        result.write_text("passed\n")
        print("WHOLE_BODY_SIM_CHECK_PASS", flush=True)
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
