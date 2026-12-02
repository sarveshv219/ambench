# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Non-contact wipe-pose training with the Press v5 flight MDP."""

from __future__ import annotations

import math
from collections.abc import Sequence

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
import torch
from isaaclab.assets import RigidObject
from isaaclab.sensors import ContactSensor, ContactSensorCfg

from ambench.controllers.control_pipeline import (
    ManipulatorAccelerationPipeline,
    PoseRateAccelerationPipeline,
)
from ambench.controllers.utils.whole_body_control import (
    arm_target_bounds,
)
from ambench.tasks.base.base_env import BaseEnv

from .wipe_window_tracking_env_cfg import WipeWindowTrackingRLCfg
from .wipe_window_tracking_reference import (
    ORIENTATION_TOLERANCE_RAD,
    PERIOD_S,
    POSITION_TOLERANCE_M,
    SUCCESS_FRACTION,
    wipe_reference,
)


class WipeWindowTrackingRL(BaseEnv):
    """Hold a sampled wipe pose without sponge or contact objectives."""

    cfg: WipeWindowTrackingRLCfg

    def __init__(self, cfg: WipeWindowTrackingRLCfg, **kwargs):
        super().__init__(cfg, **kwargs)
        self.whole_body = isinstance(self.control_pipeline, ManipulatorAccelerationPipeline)
        self.policy_actions = torch.zeros((self.num_envs, cfg.policy_action_dim), device=self.device)
        self.previous_applied_commands = torch.zeros_like(self.policy_actions)
        self.previous_requested_commands = torch.zeros_like(self.policy_actions)
        self.reference_phase = torch.zeros(self.num_envs, device=self.device)
        self.wind_force_w = torch.zeros((self.num_envs, 3), device=self.device)
        self.tracked_steps = torch.zeros(self.num_envs, device=self.device)
        self.sample_steps = torch.zeros_like(self.tracked_steps)
        self.episode_outcomes = {}

    @property
    def applied_commands(self) -> torch.Tensor:
        if not self.whole_body:
            return self.policy_actions
        applied = self.control_pipeline.applied_actions
        if not self.cfg.policy_body_rate_actions:
            return torch.cat((applied[:, :3], applied[:, 6:]), dim=-1)
        return applied

    def _setup_scene(self) -> None:
        super()._setup_scene()
        self.window_object = RigidObject(self.cfg.window_object_cfg)
        self.scene.rigid_objects["window_object"] = self.window_object
        self.scene.filter_collisions(global_prim_paths=["/World/ground"] if self.cfg.spawn_ground_plane else [])
        filters = [self.cfg.window_object_cfg.prim_path]
        if self.cfg.spawn_ground_plane:
            plane = sim_utils.get_first_matching_child_prim(
                "/World/ground", predicate=lambda prim: prim.GetTypeName() == "Plane"
            )
            if plane is None:
                raise RuntimeError("Cannot find the ground collision plane for tracking crash detection.")
            filters.append(str(plane.GetPath()))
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

    def _reference(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the selected stationary or time-varying window-local wipe reference."""
        moving = self.cfg.reference_mode == "trajectory"
        time_s = self.episode_length_buf * self.step_dt if moving else torch.zeros_like(self.reference_phase)
        local_pos, local_vel, local_acc = wipe_reference(time_s, self.reference_phase, self.cfg.reference_period_s)
        quat = self.window_object.data.root_quat_w
        position = self.window_object.data.root_pos_w + math_utils.quat_apply(quat, local_pos)
        if not moving:
            return position, torch.zeros_like(position), torch.zeros_like(position)
        return position, math_utils.quat_apply(quat, local_vel), math_utils.quat_apply(quat, local_acc)

    def set_reference_period(self, period_s: float) -> None:
        """Change moving-goal speed without changing its current position."""
        if self.cfg.reference_mode != "trajectory":
            raise ValueError("Reference-period changes require trajectory mode.")
        if not math.isfinite(period_s) or period_s <= 0:
            raise ValueError("Reference period must be positive and finite.")
        elapsed = self.episode_length_buf * self.step_dt
        self.reference_phase += 2 * math.pi * elapsed * (1 / self.cfg.reference_period_s - 1 / period_s)
        self.cfg.reference_period_s = period_s

    def _goal_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self._reference()[0], self.robot_io.command_to_link_quat(self.window_object.data.root_quat_w)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.previous_applied_commands.copy_(self.applied_commands)
        self.actions = actions.clone()
        if not self.whole_body:
            self._robot_command = self.control_pipeline.process(self.actions)

    def _apply_action(self) -> None:
        if self.whole_body:
            self._robot_command = self.control_pipeline.process(self.actions)
        super()._apply_action()
        if self.cfg.wind_force_max > 0:
            self.robot.instantaneous_wrench_composer.add_forces_and_torques(
                forces=self.wind_force_w.unsqueeze(1), body_ids=[self.robot_io.control_body_idx], is_global=True
            )

    def _get_observations(self) -> dict[str, torch.Tensor]:
        base = self.robot.data.body_link_state_w[:, self.base_link_idx]
        ee = self.robot.data.body_link_state_w[:, self.ee_link_idx]
        goal_pos, goal_quat = self._goal_pose()
        self.control_pipeline.ee_cmd_pos_w = goal_pos
        self.control_pipeline.ee_cmd_quat_w = self.window_object.data.root_quat_w
        relative_quat = math_utils.quat_mul(math_utils.quat_conjugate(ee[:, 3:7]), goal_quat)
        relative_quat = torch.where(relative_quat[:, :1] < 0, -relative_quat, relative_quat)
        joints = self.robot.data.joint_pos[:, self.arm_joint_ids]
        angular_velocity_b = math_utils.quat_apply_inverse(base[:, 3:7], base[:, 10:13])
        joint_velocity = self.robot.data.joint_vel[:, self.arm_joint_ids]
        if isinstance(self.control_pipeline, PoseRateAccelerationPipeline):
            estimate = self.control_pipeline.sample_velocity()
            angular_velocity_b = estimate.angular_velocity_b
            joint_velocity = estimate.joint_velocity
        if self.arm_joint_ids:
            lower, upper = arm_target_bounds(self.robot.data.soft_joint_pos_limits[:, self.arm_joint_ids])
            joints = (2 * joints - lower - upper) / (upper - lower)
        local_base, local_ee = base[:, :3] - self.scene.env_origins, ee[:, :3] - self.scene.env_origins
        minimum = local_base.new_tensor(self.cfg.failure_position_min)
        maximum = local_base.new_tensor(self.cfg.failure_position_max)
        normal = torch.zeros_like(local_base)
        normal[:, 0] = 1
        normal = math_utils.quat_apply(self.window_object.data.root_quat_w, normal)
        policy = torch.cat(
            (
                math_utils.quat_apply_inverse(base[:, 3:7], base[:, 7:10]),
                angular_velocity_b,
                math_utils.matrix_from_quat(base[:, 3:7]).flatten(start_dim=1),
                joints,
                math_utils.quat_apply_inverse(base[:, 3:7], goal_pos - base[:, :3]),
                math_utils.quat_apply_inverse(ee[:, 3:7], goal_pos - ee[:, :3]),
                relative_quat,
                joint_velocity,
                self.applied_commands,
                torch.minimum(local_base[:, 2:3], local_ee[:, 2:3]),
                torch.minimum(local_base - minimum, local_ee - minimum),
                torch.minimum(maximum - local_base, maximum - local_ee),
                math_utils.quat_apply_inverse(base[:, 3:7], normal),
            ),
            dim=-1,
        )
        if self.cfg.requested_history:
            policy = torch.cat((policy, self.policy_actions), dim=-1)
        window = self.window_object.data.root_state_w
        window_quat_b = math_utils.quat_mul(math_utils.quat_conjugate(base[:, 3:7]), window[:, 3:7])
        window_quat_b = torch.where(window_quat_b[:, :1] < 0, -window_quat_b, window_quat_b)
        # Plane normal is window-local +X; signed distances are negative on the spawn side.
        critic = torch.cat(
            (
                policy,
                math_utils.quat_apply_inverse(base[:, 3:7], window[:, :3] - base[:, :3]),
                window_quat_b,
                ((base[:, :3] - window[:, :3]) * normal).sum(dim=-1, keepdim=True),
                ((ee[:, :3] - window[:, :3]) * normal).sum(dim=-1, keepdim=True),
            ),
            dim=-1,
        )
        return {"policy": policy, "critic": critic}

    def _get_failure_criteria(self) -> dict[str, torch.Tensor]:
        base = self.robot.data.body_link_state_w[:, self.base_link_idx]
        ee = self.robot.data.body_link_state_w[:, self.ee_link_idx]
        local = torch.stack((base[:, :3], ee[:, :3]), dim=1) - self.scene.env_origins[:, None]
        force = torch.stack(
            [sensor.data.force_matrix_w.norm(dim=-1).squeeze(1) for sensor in self.crash_contact_sensors], dim=1
        ).amax(dim=1)
        low_clearance = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        if self.cfg.min_ee_height is not None:
            low_clearance = local[:, 1, 2] < self.cfg.min_ee_height
        return {
            "window_contact": force[:, 0] > self.cfg.crash_contact_force_n,
            "ground_contact": (
                force[:, 1] > self.cfg.crash_contact_force_n if self.cfg.spawn_ground_plane else low_clearance.clone()
            ),
            "out_of_bounds": (
                (local < local.new_tensor(self.cfg.failure_position_min))
                | (local > local.new_tensor(self.cfg.failure_position_max))
            ).any(dim=(1, 2)),
            "excessive_tilt": 1 - 2 * base[:, 4:6].square().sum(dim=-1) < self.cfg.min_upright_cos,
            "low_clearance": low_clearance,
        }

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        criteria = self._get_failure_criteria()
        crash = torch.stack(list(criteria.values())).any(dim=0)
        goal, quat = self._goal_pose()
        ee = self.robot.data.body_link_state_w[:, self.ee_link_idx]
        relative = math_utils.quat_mul(math_utils.quat_conjugate(ee[:, 3:7]), quat)
        angle = 2 * torch.atan2(relative[:, 1:].norm(dim=-1), relative[:, 0].abs())
        close = ((goal - ee[:, :3]).norm(dim=-1) < POSITION_TOLERANCE_M) & (angle < ORIENTATION_TOLERANCE_RAD)
        self.tracked_steps += close.float()
        self.sample_steps += 1
        horizon = (self.episode_length_buf >= self.max_episode_length) & ~crash
        # Tracking quality is evaluated at the time limit. This remains a
        # truncation for PPO bootstrapping, even when the quality test passes.
        success = (
            horizon
            & (self.tracked_steps / self.sample_steps >= SUCCESS_FRACTION)
            & (self.sample_steps * self.step_dt >= PERIOD_S)
        )
        self.episode_outcomes = {"success": success, "crash": crash, "timeout": horizon & ~success, **criteria}
        return crash, horizon

    def _get_success(self) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        success = self.episode_outcomes.get("success", torch.zeros(self.num_envs, dtype=torch.bool, device=self.device))
        return success, {}

    def _get_rewards(self) -> torch.Tensor:
        ee = self.robot.data.body_link_state_w[:, self.ee_link_idx]
        goal, goal_quat = self._goal_pose()
        distance = (goal - ee[:, :3]).norm(dim=-1)
        relative = math_utils.quat_mul(math_utils.quat_conjugate(ee[:, 3:7]), goal_quat)
        angle = 2 * torch.atan2(relative[:, 1:].norm(dim=-1), relative[:, 0].abs())
        actions, previous = self.applied_commands, self.previous_applied_commands
        smooth_actions, smooth_previous = actions, previous
        if self.cfg.smoothness_source == "requested":
            smooth_actions, smooth_previous = self.policy_actions, self.previous_requested_commands
        base_action_dim = 7 if self.cfg.policy_body_rate_actions else 4
        terms = {
            "position": 4.0 * torch.exp(-1.2 * distance),
            "orientation": torch.exp(-angle),
        }
        if self.whole_body:
            terms.update(
                base_smoothness=0.5
                * torch.exp(
                    -(smooth_actions[:, :base_action_dim] - smooth_previous[:, :base_action_dim]).square().sum(dim=-1)
                ),
                joint_smoothness=torch.exp(
                    -(smooth_actions[:, base_action_dim:] - smooth_previous[:, base_action_dim:]).abs().sum(dim=-1)
                ),
                action_magnitude=0.1 * torch.exp(-actions[:, :base_action_dim].square().sum(dim=-1)),
            )
        terms = {name: value * self.step_dt for name, value in terms.items()}
        terms["crash"] = -self.cfg.crash_penalty * self.episode_outcomes["crash"].float()
        reward = sum(terms.values())
        self.extras["log"] = {
            "Reward/total": reward.mean(),
            **{f"Reward/{name}": value.mean() for name, value in terms.items()},
            "Task/target_distance_m": distance.mean(),
            "Control/requested_joint_step_l1": (
                (self.policy_actions[:, base_action_dim:] - self.previous_requested_commands[:, base_action_dim:])
                .abs()
                .sum(dim=-1)
                .mean()
            ),
            "Control/applied_joint_step_l1": (
                (actions[:, base_action_dim:] - previous[:, base_action_dim:]).abs().sum(dim=-1).mean()
            ),
            "Task/orientation_error_rad": angle.mean(),
            "Task/tracked_fraction": (self.tracked_steps / self.sample_steps.clamp_min(1)).mean(),
            **{f"Terminations/{name}": value.sum() for name, value in self.episode_outcomes.items()},
        }
        if self.whole_body and self.control_output is not None:
            thrust = self.control_output.motor_thrusts
            lower, upper = self.cfg.robot_profile.robot.multirotor.actuator.thrust_limits
            self.extras["log"]["Control/rotor_saturation_fraction"] = (
                ((thrust <= lower + 1e-4) | (thrust >= upper - 1e-4)).float().mean()
            )
            self.extras["log"]["Control/command_rate_limit_fraction"] = self.control_pipeline.rate_limit_fraction.mean()
        return reward

    def _reset_idx(self, env_ids: Sequence[int] | torch.Tensor | None) -> None:
        super()._reset_idx(env_ids)
        self.event_manager.reset(env_ids)
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        self.reference_phase[env_ids] = torch.rand(len(env_ids), device=self.device) * (2 * math.pi)
        self.tracked_steps[env_ids] = self.sample_steps[env_ids] = 0
        self.policy_actions[env_ids] = 0
        self.previous_requested_commands[env_ids] = 0
        self.previous_applied_commands[env_ids] = self.applied_commands[env_ids]
