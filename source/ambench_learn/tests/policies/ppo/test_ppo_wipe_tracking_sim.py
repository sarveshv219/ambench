# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Opt-in wipe trajectory/observation/reward/reset checks with real physics."""

import os
import subprocess
import sys
import traceback
from pathlib import Path

import pytest
import torch


@pytest.mark.skipif(os.environ.get("AMBENCH_RUN_SIM_TESTS") != "1", reason="Requires a free Isaac Sim GPU")
def test_wipe_tracking_reference_rewards_and_reset(tmp_path):
    result = tmp_path / "passed"
    subprocess.run([sys.executable, __file__, str(result)], check=True, timeout=120)
    assert result.read_text() == "passed\n"


def run_sim_check(result: Path) -> None:
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(headless=True, device="cuda:0")
    env = None
    try:
        import isaaclab.utils.math as math_utils

        from ambench.tasks.base.robot_profiles import UA_QUAD_ACCELERATION
        from ambench.tasks.press_button.press_button_env_cfg import (
            PressButtonEnvUAQuadWholeBodyRLCfg,
        )
        from ambench.tasks.wipe_window.wipe_window_tracking_reference import (
            AMPLITUDE_Y_M,
            AMPLITUDE_Z_M,
            PERIOD_S,
            STANDOFF_M,
            wipe_reference,
        )
        from ambench_learn.policies.ppo.interface import policy_interface
        from ambench_learn.policies.ppo.runtime import (
            PPOVecEnv,
            make_env,
            runner_config,
        )

        contract = policy_interface("ua_quad", "wipe_window_tracking")
        assert contract["reference"] == {
            "mode": "stationary_pose_sampled_on_wipe_path",
            "period_s": PERIOD_S,
            "standoff_m": STANDOFF_M,
            "amplitude_y_m": AMPLITUDE_Y_M,
            "amplitude_z_m": AMPLITUDE_Z_M,
            "random_reset_phase": True,
        }
        time = torch.linspace(0, PERIOD_S, 37, dtype=torch.float64)
        phase = torch.full_like(time, 0.7)
        position, velocity, acceleration = wipe_reference(time, phase)
        dt = 1e-5
        plus_pos, plus_vel, _ = wipe_reference(time + dt, phase)
        minus_pos, minus_vel, _ = wipe_reference(time - dt, phase)
        torch.testing.assert_close(velocity, (plus_pos - minus_pos) / (2 * dt), atol=1e-8, rtol=1e-7)
        torch.testing.assert_close(acceleration, (plus_vel - minus_vel) / (2 * dt), atol=1e-8, rtol=1e-7)
        torch.testing.assert_close(position, wipe_reference(time + PERIOD_S, phase)[0])

        env = PPOVecEnv(
            make_env(
                num_envs=4,
                device="cuda:0",
                seed=7,
                episode_length_s=20,
                embodiment="ua_quad",
                scenario="wipe_window_tracking",
            )
        )
        task = env.unwrapped
        from ambench.controllers.control_pipeline import PoseRateAccelerationPipeline

        assert isinstance(task.control_pipeline, PoseRateAccelerationPipeline)
        assert task.controller.com_force_source == "body_thrust"
        assert UA_QUAD_ACCELERATION.control.controller.params["com_force_source"] == "reference"
        obs, _ = env.reset()
        # With feedback gains zero and no angular velocity, transporting the
        # requested wrench back to the system COM must leave zero torque.
        controller = task.controller
        attitude_gain, rate_gain = controller.attitude_gain, controller.rate_gain
        controller.attitude_gain = controller.rate_gain = 0
        acceleration = torch.zeros((4, 3), device=env.device)
        acceleration[:, 0] = 1
        controller.set_command(acceleration, torch.zeros_like(acceleration), torch.zeros(4, device=env.device))
        state = task.control_pipeline._body_state_observation(task.base_link_idx)
        wrench = controller.compute_desired_wrench(state)
        masses = task.robot.data.default_mass.to(env.device)
        com = (task.robot.data.body_com_pos_w * masses.unsqueeze(-1)).sum(1) / masses.sum(1, keepdim=True)
        offset = math_utils.quat_apply_inverse(
            state[:, 3:7], com - task.robot.data.body_com_pos_w[:, task.base_link_idx]
        )
        transported_torque = wrench[:, 3:] - torch.cross(offset, wrench[:, :3], dim=-1)
        torch.testing.assert_close(transported_torque, torch.zeros_like(transported_torque), atol=1e-6, rtol=0)
        controller.com_force_source = "reference"
        legacy = controller.compute_desired_wrench(state)
        assert (legacy[:, 3:] - torch.cross(offset, legacy[:, :3], dim=-1)).norm() > 1e-3
        controller.attitude_gain, controller.rate_gain = attitude_gain, rate_gain
        controller.com_force_source = "body_thrust"
        assert obs["policy"].shape == (4, 54) and env.num_actions == 11
        assert obs["critic"].shape == (4, 63)
        torch.testing.assert_close(obs["critic"][:, :54], obs["policy"])
        assert runner_config(scenario="wipe_window_tracking")["obs_groups"]["critic"] == ["critic"]
        assert runner_config()["obs_groups"]["critic"] == ["policy"]
        assert "button" not in task.scene.articulations and "sponge_object" not in task.scene.rigid_objects
        assert UA_QUAD_ACCELERATION.robot.asset.init_state.pos == (0.0, 0.0, 1.0)
        assert PressButtonEnvUAQuadWholeBodyRLCfg().robot_profile.robot.asset.init_state.pos == (0.0, 0.0, 1.0)
        ee = task.robot.data.body_link_state_w[:, task.ee_link_idx]
        goal, _ = task._goal_pose()
        held_goal = goal.clone()
        task.episode_length_buf += 300
        torch.testing.assert_close(task._reference()[0], held_goal)
        assert task._reference()[1].count_nonzero() == 0
        assert task._reference()[2].count_nonzero() == 0
        task.episode_length_buf -= 300
        # Moving references must advance by each environment's own episode clock.
        task.cfg.reference_mode = "trajectory"
        moving_start = task._reference()[0].clone()
        task.episode_length_buf[0] += 225
        moving_goal, moving_velocity, moving_acceleration = task._reference()
        assert (moving_goal[0] - moving_start[0]).norm() > 0.05
        torch.testing.assert_close(moving_goal[1:], moving_start[1:])
        assert moving_velocity.norm() > 0 and moving_acceleration.norm() > 0
        local, velocity, acceleration = wipe_reference(task.episode_length_buf * task.step_dt, task.reference_phase)
        quat = task.window_object.data.root_quat_w
        torch.testing.assert_close(moving_goal, task.window_object.data.root_pos_w + math_utils.quat_apply(quat, local))
        torch.testing.assert_close(moving_velocity, math_utils.quat_apply(quat, velocity))
        torch.testing.assert_close(moving_acceleration, math_utils.quat_apply(quat, acceleration))
        task.episode_length_buf[0] -= 225
        task.cfg.reference_mode = "stationary"
        torch.testing.assert_close(obs["policy"][:, 22:25], math_utils.quat_apply_inverse(ee[:, 3:7], goal - ee[:, :3]))
        task._get_dones()
        original_goal = task._goal_pose
        task._goal_pose = lambda: (ee[:, :3].clone(), ee[:, 3:7].clone())
        near = task._get_rewards().clone()
        task._goal_pose = lambda: (ee[:, :3] + ee.new_tensor((0.3, 0, 0)), ee[:, 3:7].clone())
        far = task._get_rewards().clone()
        assert (near > far).all()
        # Published weights at zero pose error and zero requested commands.
        task._goal_pose = lambda: (ee[:, :3].clone(), ee[:, 3:7].clone())
        torch.testing.assert_close(task._get_rewards(), torch.full((4,), 6.6 * task.step_dt, device=env.device))
        assert {name for name in task.extras["log"] if name.startswith("Reward/")} == {
            "Reward/total",
            "Reward/position",
            "Reward/orientation",
            "Reward/base_smoothness",
            "Reward/joint_smoothness",
            "Reward/action_magnitude",
            "Reward/crash",
        }
        # Restore Press semantics: requests alone do not change the reward;
        # normalized applied commands, after limiting, determine smoothness.
        before = task._get_rewards().clone()
        task.policy_actions.fill_(1)
        torch.testing.assert_close(task._get_rewards(), before)
        task.control_pipeline.applied_actions[:, 0] = 0.25
        expected = 6.0 + 0.6 * torch.exp(torch.tensor(-(0.25**2), device=env.device))
        torch.testing.assert_close(task._get_rewards(), expected.expand(4) * task.step_dt)
        before = task._get_rewards().clone()
        task.episode_outcomes["crash"].fill_(True)
        torch.testing.assert_close(task._get_rewards(), before - 20)
        assert task.extras["log"]["Reward/crash"].item() == -20
        task._goal_pose = original_goal
        obs, _ = env.reset()
        torch.testing.assert_close(obs["policy"][:, 29:33], task.control_pipeline.sample_velocity().joint_velocity)
        assert obs["policy"][:, 33:44].count_nonzero() == 0
        requests = torch.linspace(-2, 2, 11, device=env.device).expand(4, -1).clone()
        obs, _, _, extra = env.step(requests)
        torch.testing.assert_close(obs["policy"][:, 29:33], task.control_pipeline.sample_velocity().joint_velocity)
        torch.testing.assert_close(obs["policy"][:, 33:44], task.applied_commands)
        assert not torch.allclose(obs["policy"][:, 33:44], requests.clamp(-1, 1))
        base = task.robot.data.body_link_state_w[:, task.base_link_idx]
        ee = task.robot.data.body_link_state_w[:, task.ee_link_idx]
        window = task.window_object.data.root_state_w
        window_pos_b, window_quat_b = math_utils.subtract_frame_transforms(
            base[:, :3], base[:, 3:7], window[:, :3], window[:, 3:7]
        )
        window_quat_b = torch.where(window_quat_b[:, :1] < 0, -window_quat_b, window_quat_b)
        torch.testing.assert_close(obs["critic"][:, 54:57], window_pos_b)
        torch.testing.assert_close(obs["critic"][:, 57:61], window_quat_b)
        # Window-local X is an independent signed-distance oracle.
        base_window = math_utils.quat_apply_inverse(window[:, 3:7], base[:, :3] - window[:, :3])
        ee_window = math_utils.quat_apply_inverse(window[:, 3:7], ee[:, :3] - window[:, :3])
        torch.testing.assert_close(obs["critic"][:, 61], base_window[:, 0])
        torch.testing.assert_close(obs["critic"][:, 62], ee_window[:, 0])
        assert (obs["critic"][:, 61:] < 0).all()
        lower = base.new_tensor(task.cfg.failure_position_min)
        upper = base.new_tensor(task.cfg.failure_position_max)
        local_base, local_ee = base[:, :3] - task.scene.env_origins, ee[:, :3] - task.scene.env_origins
        torch.testing.assert_close(obs["policy"][:, 44:45], torch.minimum(local_base[:, 2:3], local_ee[:, 2:3]))
        torch.testing.assert_close(obs["policy"][:, 45:48], torch.minimum(local_base - lower, local_ee - lower))
        torch.testing.assert_close(obs["policy"][:, 48:51], torch.minimum(upper - local_base, upper - local_ee))
        torch.testing.assert_close(obs["policy"][:, 3:6], task.control_pipeline.sample_velocity().angular_velocity_b)
        repeated = task._get_observations()["policy"]
        torch.testing.assert_close(repeated, obs["policy"])
        # Controller and observations consume the same body-frame rate estimate.
        measured_state = task.control_pipeline._body_state_observation(task.base_link_idx)
        torch.testing.assert_close(measured_state[:, 10:13], obs["policy"][:, 3:6])

        # The pre-step applied state is preserved for the smoothing reward.
        assert task.previous_applied_commands.count_nonzero() == 0
        phase_other = task.reference_phase[1].clone()
        pose = task.robot.data.root_state_w[:1, :7].clone()
        pose[:, 0] = task.scene.env_origins[0, 0] + 5
        task.robot.write_root_pose_to_sim(pose, env_ids=torch.tensor([0], device=env.device))
        obs, _, done, extra = env.step(torch.zeros((4, 11), device=env.device))
        assert done[0] and extra["crash"][0] and extra["out_of_bounds"][0]
        assert not extra["success"][0]
        assert task.applied_commands[0].count_nonzero() == 0
        assert task.sample_steps[0] == 0 and task.policy_actions[0].count_nonzero() == 0
        assert obs["policy"][0, 33:44].count_nonzero() == 0
        assert obs["policy"][0, 3:6].count_nonzero() == 0
        assert obs["policy"][0, 29:33].count_nonzero() == 0
        torch.testing.assert_close(obs["critic"][:, :54], obs["policy"])
        window = task.window_object.data.root_state_w
        base_pos = task.robot.data.body_link_pos_w[:, task.base_link_idx]
        expected_distance = math_utils.quat_apply_inverse(window[:, 3:7], base_pos - window[:, :3])[:, 0]
        torch.testing.assert_close(obs["critic"][:, 61], expected_distance)
        torch.testing.assert_close(task.reference_phase[1], phase_other)
        # One physical substep gives an independent position-difference oracle
        # for the returned policy observation, including nonzero arm motion.
        task.cfg.decimation = 1
        before_q = task.robot.data.joint_pos[:, task.arm_joint_ids].clone()
        before_quat = task.robot.data.body_link_quat_w[:, task.base_link_idx].clone()
        obs, _, _, _ = env.step(torch.full((4, 11), 0.1, device=env.device))
        expected_joints = (task.robot.data.joint_pos[:, task.arm_joint_ids] - before_q) / task.physics_dt
        delta = math_utils.quat_mul(
            math_utils.quat_conjugate(before_quat), task.robot.data.body_link_quat_w[:, task.base_link_idx]
        )
        expected_angular = math_utils.axis_angle_from_quat(delta) / task.physics_dt
        torch.testing.assert_close(obs["policy"][:, 29:33], expected_joints, atol=2e-5, rtol=2e-5)
        # Float32 quaternion products can differ by ~eps / physics_dt;
        # 1e-4 rad/s remains far below the ~1e-2 rad/s solver bias.
        torch.testing.assert_close(obs["policy"][:, 3:6], expected_angular, atol=1e-4, rtol=2e-5)
        logs = extra["log"]
        total = sum(value for name, value in logs.items() if name.startswith("Reward/") and name != "Reward/total")
        torch.testing.assert_close(logs["Reward/total"], total)
        # Physical regression: the original reported-rate feedback drifted
        # roughly 30 cm in four seconds. Test the actual production pipeline,
        # with two open-loop hover replicas and two position-feedback replicas.
        task.cfg.decimation = 2
        env.reset()
        initial = task.robot.data.body_link_pos_w[:, task.base_link_idx].clone()
        for _ in range(600):
            base = task.robot.data.body_link_state_w[:, task.base_link_idx]
            actions = torch.zeros((4, 11), device=env.device)
            correction = 2 * (initial - base[:, :3]) - 2.5 * base[:, 7:10]
            actions[2:, :3] = correction[2:] / actions.new_tensor((4, 4, 3))
            obs, _, done, _ = env.step(actions)
            assert not done.any()
        displacement = (task.robot.data.body_link_pos_w[:, task.base_link_idx] - initial).norm(dim=-1)
        assert (displacement[:2] < 0.04).all(), displacement
        assert (displacement[2:] < 0.005).all(), displacement
        # Stationary arm coordinates must yield near-zero measured velocities,
        # rather than the nonzero solver velocities seen in the audit.
        assert obs["policy"][:, 29:33].abs().max() < 0.01
        result.write_text("passed\n")
        print("WIPE_TRACKING_SIM_CHECK_PASS", flush=True)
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
