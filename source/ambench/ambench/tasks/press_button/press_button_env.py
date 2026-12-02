# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Sequence

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.sensors import ContactSensor, ContactSensorCfg

from ambench.controllers.utils.whole_body_control import arm_target_bounds
from ambench.tasks.base.base_env import BaseEnv

from .press_button_env_cfg import (
    PressButtonEnvDefaultCfg,
    PressButtonEnvEERLCfg,
    PressButtonEnvUAQuadWholeBodyRLCfg,
)


class PressButton(BaseEnv):
    cfg: PressButtonEnvDefaultCfg

    def __init__(self, cfg: PressButtonEnvDefaultCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

    def _init_ids(self):
        self.button_plunger_idx = self.button.find_bodies("plunger")[0][0]
        self.button_joint_idx = self.button.find_joints("PlungerSlideJoint")[0][0]

    def _setup_scene(self):
        super()._setup_scene()

        self.wall = RigidObject(self.cfg.wall_cfg)
        self.scene.rigid_objects["wall"] = self.wall

        self.button = Articulation(self.cfg.button_cfg)
        self.scene.articulations["button"] = self.button

    def _get_success(self) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return button-pressed success."""
        button_joint_pos = self.button.data.joint_pos[:, self.button_joint_idx]
        return button_joint_pos >= self.cfg.button_pressed_threshold, {}

    def _get_observations(self) -> dict:
        """Compute observations for the policy."""

        # Get base and ee state for all environments
        # Shape: (num_envs, 13) = [pos(3), quat(4), lin_vel(3), ang_vel(3)]
        ee_state = self.robot.data.body_link_state_w[:, self.ee_link_idx, :]
        base_state = self.robot.data.body_link_state_w[:, self.base_link_idx, :]
        gripper_state = self.robot.data.joint_pos[:, self.gripper_joint_ids]

        # Button state
        button_joint_pos = self.button.data.joint_pos[:, self.button_joint_idx]
        button_pressed = (button_joint_pos >= self.cfg.button_pressed_threshold).float()
        goal_pos = self.button.data.body_link_state_w[:, self.button_plunger_idx, :3]  # (num_envs, 3)

        # Precompute batched observation components
        ee_pos = ee_state[:, 0:3]
        ee_quat = ee_state[:, 3:7]
        ee_lin_vel = ee_state[:, 7:10]
        ee_ang_vel = ee_state[:, 10:13]
        base_pos = base_state[:, 0:3]
        base_quat = base_state[:, 3:7]
        base_lin_vel = base_state[:, 7:10]
        base_ang_vel = base_state[:, 10:13]
        gripper_widths = torch.sum(gripper_state, dim=1)
        # Optional conversion to local frame in a vectorized manner
        # Arm joint states for manipulator robots (if applicable)
        if self.robot_io.has_arm:
            arm_joint_pos = self.robot.data.joint_pos[:, self.arm_joint_ids]
            arm_joint_vel = self.robot.data.joint_vel[:, self.arm_joint_ids]
        else:
            arm_joint_pos = None
            arm_joint_vel = None
        env_origins = self.scene.env_origins  # (num_envs, 3)
        ee_pos = ee_pos - env_origins
        base_pos = base_pos - env_origins
        goal_pos = goal_pos - env_origins

        # Build per-environment observations
        obs_list = []
        for env_idx in range(self.num_envs):
            env_obs = {
                # End-effector states
                "ee_pos": ee_pos[env_idx],
                "ee_quat": ee_quat[env_idx],
                "ee_lin_vel": ee_lin_vel[env_idx],
                "ee_ang_vel": ee_ang_vel[env_idx],
                # Base states
                "base_pos": base_pos[env_idx],
                "base_quat": base_quat[env_idx],
                "base_lin_vel": base_lin_vel[env_idx],
                "base_ang_vel": base_ang_vel[env_idx],
                # Gripper state
                "gripper_width": gripper_widths[env_idx].unsqueeze(0),
                # Environment-specific states
                "button_pressed": button_pressed[env_idx].unsqueeze(0),
                "goal_pos": goal_pos[env_idx],
            }
            # Add arm joint states for manipulator robots
            if arm_joint_pos is not None:
                env_obs["arm_joint_pos"] = arm_joint_pos[env_idx]
            if arm_joint_vel is not None:
                env_obs["arm_joint_vel"] = arm_joint_vel[env_idx]

            obs_list.append(env_obs)

        return {"policy": obs_list}

    def _get_rewards(self) -> torch.Tensor:
        """Compute rewards for press button task."""
        return torch.zeros(self.num_envs, device=self.device)

    def _reset_idx(self, env_ids: Sequence[int] | torch.Tensor | None):
        """Reset environment indices."""
        super()._reset_idx(env_ids)

        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self.robot._ALL_INDICES
        elif not isinstance(env_ids, torch.Tensor):
            env_ids = torch.tensor(env_ids, device=self.device, dtype=torch.long)

        button_joint_pos, button_joint_vel = (
            self.button.data.default_joint_pos[env_ids].clone(),
            self.button.data.default_joint_vel[env_ids].clone(),
        )
        self.button.write_joint_state_to_sim(button_joint_pos, button_joint_vel, None, env_ids)


class PressButtonRL(PressButton):
    """Tensor observations and shaped rewards for state-based PPO profiles.

    Constructed explicitly by the PPO entrypoints; the benchmark registrations
    retain their demonstration-oriented observations and zero rewards.
    """

    cfg: PressButtonEnvEERLCfg

    def __init__(self, cfg: PressButtonEnvEERLCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self.wind_force_w = torch.zeros((self.num_envs, 3), device=self.device)
        self.episode_outcomes = {}

    def _setup_scene(self) -> None:
        super()._setup_scene()
        self.scene.filter_collisions(global_prim_paths=["/World/ground"] if self.cfg.spawn_ground_plane else [])
        filters = [self.cfg.wall_cfg.prim_path]
        if self.cfg.spawn_ground_plane:
            ground = sim_utils.get_first_matching_child_prim(
                "/World/ground", predicate=lambda prim: prim.GetTypeName() == "Plane"
            )
            if ground is None:
                raise RuntimeError("Cannot find the ground collision plane for RL crash detection.")
            filters.append(str(ground.GetPath()))
        self.crash_contact_sensors = []
        for body_name in self.cfg.crash_contact_body_names:
            sensor = ContactSensor(
                ContactSensorCfg(
                    prim_path=f"{self.cfg.robot_profile.robot.asset.prim_path}/{body_name}",
                    filter_prim_paths_expr=filters,
                    update_period=0.0,
                )
            )
            self.scene.sensors[f"crash_{body_name}"] = sensor
            self.crash_contact_sensors.append(sensor)

    def _get_failure_criteria(self) -> dict[str, torch.Tensor]:
        ee_state = self.robot.data.body_link_state_w[:, self.ee_link_idx]
        position = ee_state[:, :3] - self.scene.env_origins
        base_state = self.robot.data.body_link_state_w[:, self.base_link_idx]
        base_position = base_state[:, :3] - self.scene.env_origins
        minimum = position.new_tensor(self.cfg.failure_position_min)
        maximum = position.new_tensor(self.cfg.failure_position_max)
        contact_force = torch.stack(
            [
                torch.linalg.vector_norm(sensor.data.force_matrix_w, dim=-1).squeeze(1)
                for sensor in self.crash_contact_sensors
            ],
            dim=1,
        ).amax(dim=1)
        ground_contact = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        if self.cfg.spawn_ground_plane:
            ground_contact = contact_force[:, 1] > self.cfg.crash_contact_force_n
        low_clearance = torch.zeros_like(ground_contact)
        if self.cfg.min_ee_height is not None:
            low_clearance = position[:, 2] < self.cfg.min_ee_height
        upright_cos = 1.0 - 2.0 * base_state[:, 4:6].square().sum(dim=-1)
        return {
            "ground_contact": ground_contact,
            "wall_contact": contact_force[:, 0] > self.cfg.crash_contact_force_n,
            "out_of_bounds": (
                (position < minimum) | (position > maximum) | (base_position < minimum) | (base_position > maximum)
            ).any(dim=-1),
            "excessive_tilt": upright_cos < self.cfg.min_upright_cos,
            "low_clearance": low_clearance,
        }

    def _get_success(self) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        pressed, _ = super()._get_success()
        failure = torch.stack(list(self._get_failure_criteria().values())).any(dim=0)
        return pressed & ~failure, {}

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        criteria = self._get_failure_criteria()
        failure = torch.stack(list(criteria.values())).any(dim=0)
        pressed, _ = super()._get_success()
        success = pressed & ~failure
        terminated = success | failure
        timeout = (self.episode_length_buf >= self.max_episode_length - 1) & ~terminated
        # Keep transition outcomes intact across automatic per-environment resets.
        self.episode_outcomes = {
            "success": success,
            "crash": failure,
            "timeout": timeout,
            "button_pressed": pressed,
            **criteria,
        }
        return terminated, timeout

    def _reset_idx(self, env_ids: Sequence[int] | torch.Tensor | None) -> None:
        super()._reset_idx(env_ids)
        self.event_manager.reset(env_ids)

    def _apply_action(self) -> None:
        super()._apply_action()
        if self.cfg.wind_force_max > 0.0:
            # Compose after RobotIO's write; the scene's ensuing write applies
            # wind together with the controller wrench for this physics step.
            self.robot.instantaneous_wrench_composer.add_forces_and_torques(
                forces=self.wind_force_w.unsqueeze(1),
                body_ids=[self.robot_io.control_body_idx],
                is_global=True,
            )

    def _get_observations(self) -> dict[str, torch.Tensor]:
        ee_state = self.robot.data.body_link_state_w[:, self.ee_link_idx]
        target = self.button.data.body_link_pos_w[:, self.button_plunger_idx]
        target = target + torch.tensor(self.cfg.target_offset, device=self.device)
        wall_axis = torch.zeros((self.num_envs, 3), device=self.device)
        wall_axis[:, 0] = 1.0
        wall_normal = math_utils.quat_apply(self.wall.data.root_quat_w, wall_axis)
        progress = self.button.data.joint_pos[:, self.button_joint_idx] / self.cfg.button_pressed_threshold
        gripper_width = self.robot.data.joint_pos[:, self.gripper_joint_ids].sum(dim=-1, keepdim=True)
        components = [
            target - ee_state[:, :3],
            ee_state[:, :3] - self.scene.env_origins,
            ee_state[:, 7:10],
            ee_state[:, 3:7],
            ee_state[:, 10:13],
            wall_normal,
            progress.unsqueeze(-1),
            gripper_width,
        ]
        if self.cfg.include_base_state:
            base_state = self.robot.data.body_link_state_w[:, self.base_link_idx]
            components.extend((
                base_state[:, :3] - self.scene.env_origins,
                base_state[:, 3:7],
                base_state[:, 7:10],
                base_state[:, 10:13],
                self.robot.data.joint_pos[:, self.arm_joint_ids],
                self.robot.data.joint_vel[:, self.arm_joint_ids],
            ))
        return {"policy": torch.cat(components, dim=-1)}

    def _get_rewards(self) -> torch.Tensor:
        ee_state = self.robot.data.body_link_state_w[:, self.ee_link_idx]
        target = self.button.data.body_link_pos_w[:, self.button_plunger_idx]
        target = target + torch.tensor(self.cfg.target_offset, device=self.device)
        distance = torch.linalg.vector_norm(target - ee_state[:, :3], dim=-1)
        progress = self.button.data.joint_pos[:, self.button_joint_idx] / self.cfg.button_pressed_threshold
        terms = {
            "distance": -self.cfg.distance_reward_scale * distance * self.step_dt,
            "button_progress": self.cfg.press_reward_scale * progress.clamp(0.0, 1.0) * self.step_dt,
            "velocity": -self.cfg.velocity_penalty_scale * ee_state[:, 7:10].square().sum(dim=-1) * self.step_dt,
            "success": self.cfg.success_reward * self.episode_outcomes["success"].float(),
            "crash": -self.cfg.crash_penalty * self.episode_outcomes["crash"].float(),
        }
        return self._log_reward_terms(terms, distance, progress)

    def _log_reward_terms(
        self, terms: dict[str, torch.Tensor], distance: torch.Tensor, progress: torch.Tensor
    ) -> torch.Tensor:
        """Publish pre-reset reward contributions and transition outcomes."""
        reward = sum(terms.values())
        # Publish a fresh snapshot before automatic resets change task state.
        self.extras["log"] = {
            "Reward/total": reward.mean(),
            **{f"Reward/{name}": value.mean() for name, value in terms.items()},
            "Task/target_distance_m": distance.mean(),
            "Task/button_press_fraction": progress.clamp(0.0, 1.0).mean(),
            **{
                f"Terminations/{name}": value.sum()
                for name, value in self.episode_outcomes.items()
                if name != "button_pressed"
            },
        }
        output = self.control_output
        if output is not None and output.motor_thrusts is not None:
            thrust = output.motor_thrusts
            minimum, maximum = self.cfg.robot_profile.robot.multirotor.actuator.thrust_limits
            saturated = (thrust <= minimum + 1e-4) | (thrust >= maximum - 1e-4)
            self.extras["log"]["Control/rotor_saturation_fraction"] = saturated.float().mean()
        return reward


class PressButtonWholeBodyRL(PressButtonRL):
    """Learn coordinated flight and arm motion beneath a task-space pose goal."""

    cfg: PressButtonEnvUAQuadWholeBodyRLCfg

    def __init__(self, cfg: PressButtonEnvUAQuadWholeBodyRLCfg, **kwargs):
        super().__init__(cfg, **kwargs)
        self.previous_actions = torch.zeros_like(self.actions[:, :-1])

    def _goal_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the button-relative EE-link target with authored frame correction."""
        wall_quat = self.wall.data.root_quat_w
        offset = self.actions.new_tensor(self.cfg.target_offset).expand(self.num_envs, -1)
        position = self.button.data.body_link_pos_w[:, self.button_plunger_idx]
        position = position + math_utils.quat_apply(wall_quat, offset)
        return position, self.robot_io.command_to_link_quat(wall_quat)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.previous_actions.copy_(self.control_pipeline.applied_actions)
        self.actions = actions.clamp(-1.0, 1.0).clone()

    def _apply_action(self) -> None:
        # Refresh attitude feedback at 300 Hz; the policy holds its command at 150 Hz.
        self._robot_command = self.control_pipeline.process(self.actions)
        super()._apply_action()

    def _reset_idx(self, env_ids: Sequence[int] | torch.Tensor | None) -> None:
        super()._reset_idx(env_ids)
        self.actions[env_ids] = 0.0
        self.previous_actions[env_ids] = self.control_pipeline.applied_actions[env_ids]

    def _get_observations(self) -> dict[str, torch.Tensor]:
        base = self.robot.data.body_link_state_w[:, self.base_link_idx]
        ee = self.robot.data.body_link_state_w[:, self.ee_link_idx]
        goal_pos, goal_quat = self._goal_pose()
        # Evaluation's EE reference denotes the task goal for this controller.
        self.control_pipeline.ee_cmd_pos_w = goal_pos
        self.control_pipeline.ee_cmd_quat_w = self.wall.data.root_quat_w
        relative_quat = math_utils.quat_mul(math_utils.quat_conjugate(ee[:, 3:7]), goal_quat)
        relative_quat = torch.where(relative_quat[:, :1] < 0.0, -relative_quat, relative_quat)
        joint_pos = self.robot.data.joint_pos[:, self.arm_joint_ids]
        limits = self.robot.data.soft_joint_pos_limits[:, self.arm_joint_ids]
        lower, upper = arm_target_bounds(limits)
        normalized_joints = (2.0 * joint_pos - lower - upper) / (upper - lower).clamp_min(1e-6)
        local_base, local_ee = base[:, :3] - self.scene.env_origins, ee[:, :3] - self.scene.env_origins
        wall_axis = torch.zeros_like(local_base)
        wall_axis[:, 0] = 1.0
        wall_normal = math_utils.quat_apply(self.wall.data.root_quat_w, wall_axis)
        minimum = local_base.new_tensor(self.cfg.failure_position_min)
        maximum = local_base.new_tensor(self.cfg.failure_position_max)
        progress = self.button.data.joint_pos[:, self.button_joint_idx] / self.cfg.button_pressed_threshold
        observations = torch.cat(
            (
                math_utils.quat_apply_inverse(base[:, 3:7], base[:, 7:10]),
                math_utils.quat_apply_inverse(base[:, 3:7], base[:, 10:13]),
                math_utils.matrix_from_quat(base[:, 3:7]).flatten(start_dim=1),
                normalized_joints,
                math_utils.quat_apply_inverse(base[:, 3:7], goal_pos - base[:, :3]),
                math_utils.quat_apply_inverse(ee[:, 3:7], goal_pos - ee[:, :3]),
                relative_quat,
                self.robot.data.joint_vel[:, self.arm_joint_ids],
                self.control_pipeline.applied_actions,
                progress.unsqueeze(-1),
                torch.minimum(local_base[:, 2:3], local_ee[:, 2:3]),
                torch.minimum(local_base - minimum, local_ee - minimum),
                torch.minimum(maximum - local_base, maximum - local_ee),
                math_utils.quat_apply_inverse(base[:, 3:7], wall_normal),
            ),
            dim=-1,
        )
        return {"policy": observations}

    def _get_rewards(self) -> torch.Tensor:
        ee = self.robot.data.body_link_state_w[:, self.ee_link_idx]
        goal_pos, goal_quat = self._goal_pose()
        distance = torch.linalg.vector_norm(goal_pos - ee[:, :3], dim=-1)
        relative_quat = math_utils.quat_mul(math_utils.quat_conjugate(ee[:, 3:7]), goal_quat)
        angle = 2.0 * torch.atan2(relative_quat[:, 1:].norm(dim=-1), relative_quat[:, 0].abs())
        actions, previous = self.control_pipeline.applied_actions, self.previous_actions
        progress = self.button.data.joint_pos[:, self.button_joint_idx] / self.cfg.button_pressed_threshold
        # Paper Table 1: pose quality and smoothness. Integrate rates over physical
        # time; normalized action units are an explicit adaptation to this robot.
        terms = {
            "position": self.cfg.pose_position_weight * torch.exp(-self.cfg.pose_position_scale * distance),
            "orientation": self.cfg.pose_orientation_weight * torch.exp(-angle),
            "base_smoothness": self.cfg.base_smoothness_weight * torch.exp(
                -(actions[:, :7] - previous[:, :7]).square().sum(dim=-1)
            ),
            "joint_smoothness": self.cfg.joint_smoothness_weight * torch.exp(
                -(actions[:, 7:] - previous[:, 7:]).abs().sum(dim=-1)
            ),
            "action_magnitude": self.cfg.action_magnitude_weight * torch.exp(-actions[:, :7].square().sum(dim=-1)),
            "button_progress": self.cfg.press_reward_scale * progress.clamp(0.0, 1.0) * torch.exp(-20.0 * distance),
        }
        terms = {name: value * self.step_dt for name, value in terms.items()}
        terms["success"] = self.cfg.success_reward * self.episode_outcomes["success"].float()
        terms["crash"] = -self.cfg.crash_penalty * self.episode_outcomes["crash"].float()
        reward = self._log_reward_terms(terms, distance, progress)
        self.extras["log"]["Task/orientation_error_rad"] = angle.mean()
        self.extras["log"]["Control/command_rate_limit_fraction"] = self.control_pipeline.rate_limit_fraction.mean()
        return reward
