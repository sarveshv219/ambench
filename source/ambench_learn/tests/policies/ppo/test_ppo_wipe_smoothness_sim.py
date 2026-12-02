# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Opt-in paired command-history and smoothness tests using real physics."""

import os
import subprocess
import sys
import traceback
from pathlib import Path

import pytest
import torch


@pytest.mark.skipif(os.environ.get("AMBENCH_RUN_SIM_TESTS") != "1", reason="Requires a free Isaac Sim GPU")
def test_wipe_smoothness_ab_and_history(tmp_path):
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
                requested_history=True,
                smoothness_source="requested",
            )
        )
        task = env.unwrapped
        obs, _ = env.reset()
        assert obs["policy"].shape == (4, 65) and obs["critic"].shape == (4, 74)
        assert obs["policy"][:, 54:65].count_nonzero() == 0
        torch.testing.assert_close(obs["critic"][:, :65], obs["policy"])
        for i in range(8):
            actions = torch.zeros((4, 11), device=env.device)
            actions[:, 7:] = 2 if i % 2 == 0 else -2
            obs, reward, done, extras = env.step(actions)
            assert not done.any()
            requested = actions.clamp(-1, 1)
            previous = torch.zeros_like(requested) if i == 0 else -requested
            torch.testing.assert_close(task.previous_requested_commands, previous)
            torch.testing.assert_close(obs["policy"][:, 54:65], requested)
            torch.testing.assert_close(obs["policy"][:, 33:44], task.applied_commands)
            torch.testing.assert_close(obs["critic"][:, :65], obs["policy"])
            expected_joint = torch.exp(-(requested[:, 7:] - previous[:, 7:]).abs().sum(-1)) * task.step_dt
            torch.testing.assert_close(extras["log"]["Reward/joint_smoothness"], expected_joint.mean())
            requested_reward = reward.clone()
            requested_terms = {key: value.clone() for key, value in extras["log"].items()}
            task.cfg.smoothness_source = "applied"
            applied_reward = task._get_rewards()
            applied_terms = task.extras["log"]
            for name in ("position", "orientation", "action_magnitude", "crash"):
                torch.testing.assert_close(requested_terms[f"Reward/{name}"], applied_terms[f"Reward/{name}"])
            torch.testing.assert_close(
                requested_terms["Reward/base_smoothness"], applied_terms["Reward/base_smoothness"]
            )
            assert (applied_reward > requested_reward).all()
            difference = applied_terms["Reward/joint_smoothness"] - requested_terms["Reward/joint_smoothness"]
            torch.testing.assert_close((applied_reward - requested_reward).mean(), difference)
            total = sum(
                value for key, value in applied_terms.items() if key.startswith("Reward/") and key != "Reward/total"
            )
            torch.testing.assert_close(total, applied_terms["Reward/total"])
            task.cfg.smoothness_source = "requested"
        # A reset must clear only the ended environment's request history.
        pose = task.robot.data.root_state_w[:1, :7].clone()
        pose[:, 0] = task.scene.env_origins[0, 0] + 5
        task.robot.write_root_pose_to_sim(pose, env_ids=torch.tensor([0], device=env.device))
        action = torch.full((4, 11), 0.25, device=env.device)
        obs, _, done, extras = env.step(action)
        assert done[0] and extras["out_of_bounds"][0] and not done[1:].any()
        assert extras["log"]["Reward/crash"].item() == -5
        assert obs["policy"][0, 54:65].count_nonzero() == 0
        assert task.previous_requested_commands[0].count_nonzero() == 0
        obs, _, _, _ = env.step(torch.zeros_like(action))
        assert task.previous_requested_commands[0].count_nonzero() == 0
        torch.testing.assert_close(task.previous_requested_commands[1:], action[1:])
        torch.testing.assert_close(obs["policy"][:, 33:44], task.applied_commands)
        # Critic geometry follows the enlarged actor prefix, with no history leaking into it.
        base = task.robot.data.body_link_state_w[:, task.base_link_idx]
        window = task.window_object.data.root_state_w
        import isaaclab.utils.math as math_utils

        relative = math_utils.quat_apply_inverse(base[:, 3:7], window[:, :3] - base[:, :3])
        torch.testing.assert_close(obs["critic"][:, 65:68], relative)
        result.write_text("passed\n")
        print("WIPE_SMOOTHNESS_AB_SIM_CHECK_PASS", flush=True)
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
