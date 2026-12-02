# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Opt-in real-physics INDI disturbance, sample-time and isolated-reset checks."""

import os
import subprocess
import sys
import traceback
from pathlib import Path

import pytest
import torch


@pytest.mark.skipif(os.environ.get("AMBENCH_RUN_SIM_TESTS") != "1", reason="Requires Isaac Sim GPU")
def test_indi_disturbance_and_reset(tmp_path):
    result = tmp_path / "passed"
    subprocess.run([sys.executable, __file__, str(result)], check=True, timeout=120)
    assert result.read_text() == "passed\n"


def run_sim_check(result: Path) -> None:
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(headless=True, device="cuda:0")
    env = None
    try:
        from ambench.controllers.incremental_attitude_ctrl import (
            IncrementalAttitudeController,
        )
        from ambench_learn.policies.ppo.runtime import PPOVecEnv, make_env

        env = PPOVecEnv(
            make_env(
                num_envs=2,
                device="cuda:0",
                seed=42,
                episode_length_s=20.0,
                embodiment="ua_quad",
                scenario="wipe_window_tracking",
                requested_history=True,
                attitude_controller="indi",
            )
        )
        task = env.unwrapped
        assert isinstance(task.controller, IncrementalAttitudeController)
        obs, _ = env.reset()
        assert obs["policy"].shape == (2, 65) and obs["critic"].shape == (2, 74)
        initial = task.robot.data.body_link_pos_w[:, task.base_link_idx].clone()
        disturbance = torch.zeros((2, 3), device=env.device)
        original_apply = task._apply_action

        def apply_with_disturbance():
            original_apply()
            task.robot.instantaneous_wrench_composer.add_forces_and_torques(
                torques=disturbance[:, None], body_ids=[task.robot_io.control_body_idx], is_global=True
            )

        task._apply_action = apply_with_disturbance
        with torch.inference_mode():
            for step in range(600):
                base = task.robot.data.body_link_state_w[:, task.base_link_idx]
                actions = torch.zeros((2, 11), device=env.device)
                actions[:, :3] = (2 * (initial - base[:, :3]) - 2.5 * base[:, 7:10]) / actions.new_tensor((4, 4, 3))
                disturbance.zero_()
                if 150 <= step < 300:
                    disturbance[:, 0] = disturbance.new_tensor((0.12, -0.12))
                obs, _, done, _ = env.step(actions)
                assert not done.any()
                assert torch.isfinite(task.control_output.desired_wrench_b).all()
                expected_time = task.sim.current_time - task.physics_dt
                assert (task.controller.indi.previous_time - expected_time).abs().max() < 1e-8
                if 250 <= step < 300:
                    quat = task.robot.data.body_link_quat_w[:, task.base_link_idx]
                    tilt = torch.acos((1 - 2 * quat[:, 1:3].square().sum(-1)).clamp(-1, 1))
                    assert (tilt < 0.02).all(), tilt
            state = task.controller.indi
            retained = state.filtered_torque[1].clone()
            retained_rate = state.previous_omega[1].clone()
            task._reset_idx(torch.tensor([0], device=env.device))
            assert not state.initialized[0] and state.initialized[1]
            assert state.requested_torque[0].count_nonzero() == 0
            torch.testing.assert_close(state.filtered_torque[1], retained)
            torch.testing.assert_close(state.previous_omega[1], retained_rate)
            measured_state = task.control_pipeline._body_state_observation(task.base_link_idx)
            task.controller.compute_desired_wrench(measured_state)
            assert state.initialized.all()
            assert state.measured_acceleration[0].count_nonzero() == 0
            obs, _, done, _ = env.step(torch.zeros((2, 11), device=env.device))
            assert not done.any()
            assert torch.isfinite(task.control_output.desired_wrench_b).all()
        result.write_text("passed\n")
        print("INDI_SIM_DISTURBANCE_RESET_PASS", flush=True)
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
