# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Check the compact acceleration/yaw/arm policy boundary and goal-directed motion."""

import os
import subprocess
import sys
import traceback
from pathlib import Path

import pytest
import torch


@pytest.mark.skipif(os.environ.get("AMBENCH_RUN_SIM_TESTS") != "1", reason="Requires Isaac Sim GPU")
def test_acceleration_only_actions_rewards_history_and_translation(tmp_path):
    result = tmp_path / "passed"
    subprocess.run([sys.executable, __file__, str(result)], check=True, timeout=120)
    assert result.read_text() == "passed\n"


def run_sim_check(result: Path) -> None:
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(headless=True, device="cuda:0")
    env = None
    try:
        from ambench_learn.policies.ppo.runtime import PPOVecEnv, make_env

        env = PPOVecEnv(
            make_env(
                num_envs=4,
                device="cuda:0",
                seed=42,
                episode_length_s=20,
                embodiment="ua_quad",
                scenario="wipe_window_tracking",
                policy_body_rate_actions=False,
                requested_history=True,
            )
        )
        task = env.unwrapped
        obs, _ = env.reset()
        assert env.num_actions == 8
        assert obs["policy"].shape == (4, 59) and obs["critic"].shape == (4, 68)
        assert task.applied_commands.shape == (4, 8)
        task._get_dones()
        initial_reward = task._get_rewards().clone()
        # The first native arm channel must still receive joint smoothness, not magnitude scoring.
        task.control_pipeline.applied_actions[:, 7] = 0.25
        expected_delta = (torch.exp(torch.tensor(-0.25, device=env.device)) - 1) * task.step_dt
        torch.testing.assert_close(task._get_rewards() - initial_reward, expected_delta.expand(4))
        task.control_pipeline.applied_actions.zero_()
        task.control_pipeline.applied_actions[:, 6] = 0.25
        expected_delta = 0.6 * (torch.exp(torch.tensor(-(0.25**2), device=env.device)) - 1) * task.step_dt
        torch.testing.assert_close(task._get_rewards() - initial_reward, expected_delta.expand(4))
        env.reset()
        request = torch.linspace(-2, 2, 8, device=env.device).expand(4, -1).clone()
        obs, _, done, _ = env.step(request)
        assert not done.any()
        assert task.controller.body_rates.count_nonzero() == 0
        assert task.control_pipeline.applied_actions[:, 3:6].count_nonzero() == 0
        compact = torch.cat(
            (task.control_pipeline.applied_actions[:, :3], task.control_pipeline.applied_actions[:, 6:]), dim=-1
        )
        torch.testing.assert_close(obs["policy"][:, 33:41], compact)
        torch.testing.assert_close(obs["policy"][:, 51:59], request.clamp(-1, 1))
        torch.testing.assert_close(obs["critic"][:, :59], obs["policy"])
        assert task.previous_applied_commands.count_nonzero() == 0
        assert task.previous_requested_commands.count_nonzero() == 0
        # Known feedback commands must translate the base in each horizontal direction.
        env.reset()
        initial = task.robot.data.body_link_pos_w[:, task.base_link_idx].clone()
        target = initial + initial.new_tensor(((0.15, 0, 0), (-0.15, 0, 0), (0, 0.15, 0), (0, -0.15, 0)))
        for _ in range(600):
            base = task.robot.data.body_link_state_w[:, task.base_link_idx]
            action = torch.zeros((4, 8), device=env.device)
            action[:, :3] = (2 * (target - base[:, :3]) - 2.5 * base[:, 7:10]) / action.new_tensor((4, 4, 3))
            obs, _, done, _ = env.step(action)
            assert not done.any()
            assert task.controller.body_rates.count_nonzero() == 0
        error = (task.robot.data.body_link_pos_w[:, task.base_link_idx] - target).norm(dim=-1)
        assert (error < 0.025).all(), error
        print("ACCELERATION_ONLY_TRANSLATION_ERRORS", error.tolist(), flush=True)
        # Automatic reset must clear both compact histories only for the ended environment.
        pose = task.robot.data.root_state_w[:1, :7].clone()
        pose[:, 0] = task.scene.env_origins[0, 0] + 5
        task.robot.write_root_pose_to_sim(pose, env_ids=torch.tensor([0], device=env.device))
        obs, _, done, extras = env.step(torch.zeros((4, 8), device=env.device))
        assert done[0] and extras["out_of_bounds"][0] and not done[1:].any()
        assert obs["policy"][0, 33:41].count_nonzero() == 0
        assert obs["policy"][0, 51:59].count_nonzero() == 0
        assert task.previous_requested_commands[0].count_nonzero() == 0
        result.write_text("passed\n")
        print("ACCELERATION_ONLY_SIM_CHECK_PASS", flush=True)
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
