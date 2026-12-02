# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Versioned observation/action contract shared by PPO training and evaluation."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import torch

from ambench.controllers.utils.whole_body_control import (
    ACCELERATION_LIMITS,
    ARM_TARGET_RATE_LIMIT,
    BODY_RATE_LIMIT,
    YAW_LIMIT,
    YAW_TARGET_RATE_LIMIT,
)
from ambench_learn.policies.ppo.curriculum import (
    goal_period_at_iteration,
    make_goal_period_curriculum,
)

TASK = "PressButton-Am-EE-Abs-PID-Direct-v0"
TASKS = {
    "ee": TASK,
    "ua_quad": "PressButton-Am-UAQuad-Abs-PID-Direct-v0",
}
SCENARIOS = ("press_button", "wipe_window_tracking")
CRASH_RULE_FIELDS = (
    "crash_penalty",
    "crash_contact_force_n",
    "min_ee_height",
    "min_upright_cos",
    "failure_position_min",
    "failure_position_max",
)
POLICY_INTERFACE = {
    "version": 3,
    "task": TASK,
    "embodiment": "ee",
    "environment": "PressButtonRL",
    "observations": [
        "target_minus_ee_xyz",
        "ee_xyz_env_local",
        "ee_linear_velocity_world",
        "ee_quaternion_wxyz",
        "ee_angular_velocity_world",
        "wall_normal_world",
        "button_press_fraction",
        "gripper_width",
    ],
    "observation_dim": 21,
    "action_representation": "ee_position_delta_env_local",
    "action_scale_m": 0.01,
    "workspace_min": [-0.25, -1.5, 0.3],
    "workspace_max": [2.4, 1.5, 1.8],
    "fixed_quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
    "fixed_gripper": -1.0,
    "policy_hz": 120,
    "termination_contract": "physical_ground_contact_optional_clearance_failure_priority",
}


def policy_interface(
    embodiment: str,
    scenario: str = "press_button",
    *,
    policy_body_rate_actions: bool = True,
    requested_history: bool = False,
    smoothness_source: str = "applied",
    attitude_controller: str = "pd",
    reference_mode: str = "stationary",
    goal_period_curriculum: dict | None = None,
) -> dict:
    """Build a checkpoint contract for an explicitly supported robot profile."""
    if embodiment not in TASKS:
        raise ValueError(f"Unsupported PPO embodiment: {embodiment}")
    if scenario not in SCENARIOS:
        raise ValueError(f"Unsupported PPO scenario: {scenario}")
    if not policy_body_rate_actions and (scenario, embodiment) != ("wipe_window_tracking", "ua_quad"):
        raise ValueError("Disabling policy body-rate actions requires wipe_window_tracking/ua_quad.")
    if smoothness_source not in ("applied", "requested"):
        raise ValueError("Unsupported smoothness source.")
    if (requested_history or smoothness_source != "applied") and (scenario, embodiment) != (
        "wipe_window_tracking",
        "ua_quad",
    ):
        raise ValueError("Requested-command experiments require wipe_window_tracking/ua_quad.")
    if smoothness_source == "requested" and not requested_history:
        raise ValueError("Requested smoothness requires requested-command history observations.")
    if attitude_controller not in ("pd", "indi"):
        raise ValueError("Unsupported attitude controller.")
    if attitude_controller == "indi" and (scenario, embodiment) != ("wipe_window_tracking", "ua_quad"):
        raise ValueError("INDI requires wipe_window_tracking/ua_quad.")
    if reference_mode not in ("stationary", "trajectory"):
        raise ValueError("Unsupported reference mode.")
    if reference_mode == "trajectory" and scenario != "wipe_window_tracking":
        raise ValueError("Trajectory references require wipe_window_tracking.")
    interface = copy.deepcopy(POLICY_INTERFACE)
    interface.update(task=TASKS[embodiment], embodiment=embodiment)
    if embodiment == "ua_quad":
        interface = {
            "version": 5,
            "task": TASKS[embodiment],
            "embodiment": embodiment,
            "environment": "PressButtonWholeBodyRL",
            "observations": [
                "base_linear_velocity_body",
                "base_angular_velocity_body",
                "base_rotation_matrix_world_row_major",
                "arm_joint_positions_normalized",
                "goal_position_base_frame",
                "goal_position_ee_frame",
                "goal_quaternion_ee_frame_wxyz_positive_w",
                "arm_joint_velocities",
                "previous_applied_command",
                "button_press_fraction",
                "minimum_base_ee_height",
                "lower_workspace_clearances",
                "upper_workspace_clearances",
                "wall_normal_base_frame",
            ],
            "observation_dim": 55,
            "action_dim": 11,
            "action_representation": "normalized_acceleration_world_body_rates_bounded_yaw_arm_positions_slew_limited",
            "acceleration_limits_m_s2": list(ACCELERATION_LIMITS),
            "body_rate_limit_rad_s": BODY_RATE_LIMIT,
            "yaw_limit_rad": YAW_LIMIT,
            "yaw_target_rate_limit_rad_s": YAW_TARGET_RATE_LIMIT,
            "arm_target_rate_limit_rad_s": ARM_TARGET_RATE_LIMIT,
            "command_limiter_hz": 300,
            "command_limiter_reset": "default_root_yaw_and_default_joint_positions",
            "joint_targets": "soft_joint_limits_intersect_plus_minus_pi_over_two",
            "fixed_gripper": -1.0,
            "policy_hz": 150,
            "controller_hz": 300,
            "controller": "geometric_pd_attitude_16_rate_6_com_feedforward_no_indi",
            "reward_contract": "paper_pose_smoothness_rates_applied_commands_button2_success200_crash20",
            "termination_contract": POLICY_INTERFACE["termination_contract"],
        }
    if scenario == "wipe_window_tracking":
        quad = embodiment == "ua_quad"
        interface.update(
            version=7,
            scenario=scenario,
            task=f"WipeWindowTracking-{'UAQuad' if quad else 'EE'}-PPO-v0",
            environment="WipeWindowTrackingRL",
            benchmark_task=f"WipeWindow-Am-{'UAQuad' if quad else 'EE'}-Abs-PID-Direct-v0",
            observation_dim=54 if quad else 38,
            critic_observation_dim=63 if quad else 47,
            critic_observations=[
                "actor_observations",
                "window_position_base_frame",
                "window_quaternion_base_frame_wxyz_positive_w",
                "base_signed_distance_to_window_plane_m",
                "ee_signed_distance_to_window_plane_m",
            ],
            window_plane_convention="window_origin_local_x_normal_negative_on_spawn_side",
            action_dim=11 if quad else 3,
            observations=[
                "base_linear_velocity_body",
                "base_angular_velocity_body",
                "base_rotation_matrix_world_row_major",
                "arm_joint_positions_normalized",
                "goal_position_base_frame",
                "goal_position_ee_frame",
                "goal_quaternion_ee_frame_wxyz_positive_w",
                "arm_joint_velocities_rad_s",
                "previous_applied_command",
                "minimum_base_ee_height",
                "lower_workspace_clearances",
                "upper_workspace_clearances",
                "window_normal_base_frame",
            ],
            policy_hz=150,
            controller_hz=300 if quad else 150,
            controller="geometric_pd_attitude_16_rate_6_body_thrust_com_feedforward_no_indi" if quad else "ee_pid",
            reference={
                "mode": "stationary_pose_sampled_on_wipe_path",
                "period_s": 6.0,
                "standoff_m": 0.6,
                "amplitude_y_m": 0.15,
                "amplitude_z_m": 0.10,
                "random_reset_phase": True,
            },
            initial_base_position=[1.0, 0.0, 1.3] if quad else [1.4, 0.0, 1.0],
            window_reset_xy_range_m=[-0.05, 0.05],
            success={
                "position_tolerance_m": 0.05,
                "orientation_tolerance_rad": 0.3,
                "tracked_fraction": 0.8,
                "minimum_duration_s": 6.0,
            },
            reward_contract="press_v5_pose_normalized_applied_smoothness_dt_scaled_crash20_no_button_rewards",
            reward_action_units="normalized_applied_commands_after_slew_limiting",
            velocity_measurement=(
                "quaternion_body_rates_and_bounded_joint_backward_differences_physics_timestamp_zero_on_reset"
                if quad
                else "simulator"
            ),
            termination_contract="no_contact_window_ground_tilt_workspace_quality_at_horizon_v1",
        )
    if requested_history:
        interface.update(
            version=8,
            requested_history=True,
            smoothness_source=smoothness_source,
            observation_dim=65,
            critic_observation_dim=74,
        )
        interface["observations"].append("previous_requested_command_clipped_before_slew_limiting")
        if smoothness_source == "requested":
            interface["reward_contract"] = "press_v5_pose_normalized_requested_smoothness_applied_magnitude_dt_crash20"
            interface["reward_action_units"] = "normalized_requested_smoothness_applied_magnitude"
    if not policy_body_rate_actions:
        interface.update(
            version=9,
            policy_body_rate_actions=False,
            action_dim=8,
            observation_dim=59 if requested_history else 51,
            critic_observation_dim=68 if requested_history else 60,
            action_representation="normalized_acceleration_world_bounded_yaw_arm_positions_slew_limited_zero_rates",
            action_channels=[
                "acceleration_x",
                "acceleration_y",
                "acceleration_z",
                "yaw",
                "joint_1",
                "joint_2",
                "joint_3",
                "joint_4",
            ],
            fixed_body_rates_b_rad_s=[0.0, 0.0, 0.0],
        )
        interface.pop("body_rate_limit_rad_s")
    if attitude_controller == "indi":
        interface.update(
            version=10,
            attitude_controller="indi",
            controller="fixed_effectiveness_torque_indi_attitude_16_rate_6_body_thrust_com_feedforward",
            indi_filter_cutoff_hz=20.0,
        )
    if reference_mode == "trajectory":
        interface.update(version=11, reference_mode="trajectory")
        interface["reference"]["mode"] = "continuous_figure_eight"
    if goal_period_curriculum is not None:
        if reference_mode != "trajectory":
            raise ValueError("Goal-period curriculum requires trajectory mode.")
        expected = make_goal_period_curriculum(
            goal_period_curriculum["start_period_s"],
            goal_period_curriculum["end_period_s"],
            goal_period_curriculum["end_iteration"] + 1,
        )
        if expected != goal_period_curriculum:
            raise ValueError("Unsupported goal-period curriculum contract.")
        interface["version"] = 12
        interface["reference"]["period_s"] = expected["start_period_s"]
        interface["reference"]["period_curriculum"] = expected
    return interface


def add_perturbation_args(parser: argparse.ArgumentParser) -> None:
    """Add EE force and velocity-impulse controls, independent of rotor aerodynamics."""
    parser.add_argument("--wind-force-max", type=float, default=None, help="Wind-force bound per world axis in N.")
    parser.add_argument(
        "--push-velocity-max", type=float, default=None, help="Push delta-velocity bound per world axis in m/s."
    )
    parser.add_argument("--wind-interval-s", type=float, nargs=2, default=None, metavar=("MIN", "MAX"))
    parser.add_argument("--push-interval-s", type=float, nargs=2, default=None, metavar=("MIN", "MAX"))


def perturbation_config(args: argparse.Namespace, saved: dict | None = None) -> dict:
    """Resolve optional overrides and validate physical magnitudes and intervals."""
    config = {
        "wind_force_max": 0.0,
        "push_velocity_max": 0.0,
        "wind_interval_s": [1.0, 3.0],
        "push_interval_s": [2.0, 5.0],
        **(saved or {}),
    }
    for name in config:
        value = getattr(args, name, None)
        if value is not None:
            config[name] = value
    for name in ("wind_force_max", "push_velocity_max"):
        if not math.isfinite(config[name]) or config[name] < 0.0:
            raise ValueError(f"{name} must be finite and nonnegative.")
    for name in ("wind_interval_s", "push_interval_s"):
        minimum, maximum = config[name]
        if not all(math.isfinite(value) for value in (minimum, maximum)) or not 0.0 < minimum <= maximum:
            raise ValueError(f"{name} must contain positive finite intervals in increasing order.")
    return config


def termination_reason(outcomes: dict[str, torch.Tensor], env_index: int = 0) -> str:
    """Report failures before success or timeouts when multiple conditions coincide."""
    for name in (
        "ground_contact",
        "wall_contact",
        "window_contact",
        "out_of_bounds",
        "excessive_tilt",
        "low_clearance",
        "crash",
        "success",
        "timeout",
    ):
        if name in outcomes and outcomes[name][env_index].item():
            return name
    raise ValueError("The episode has no terminal outcome.")


def whole_body_policy_actions(actions: torch.Tensor, *, policy_body_rate_actions: bool = True) -> torch.Tensor:
    """Expand normalized policy actions into the native controller command and closed gripper.

    The reduced layout is acceleration XYZ, heading, then four arm targets.
    Independent body-rate feedforward is fixed to zero in that layout.
    """
    expected = 11 if policy_body_rate_actions else 8
    if actions.ndim != 2 or actions.shape[1] != expected:
        raise ValueError(f"Expected {expected} normalized whole-body policy actions.")
    clipped = actions.clamp(-1.0, 1.0)
    if not policy_body_rate_actions:
        clipped = torch.cat((clipped[:, :3], torch.zeros_like(clipped[:, :3]), clipped[:, 3:]), dim=-1)
    return torch.cat((clipped, -torch.ones_like(clipped[:, :1])), dim=-1)


def position_actions(actions: torch.Tensor, ee_pos_local: torch.Tensor) -> torch.Tensor:
    """Map normalized XYZ updates to bounded absolute EE poses and a closed gripper.

    The target is relative to the measured EE position each control step. This
    function uses no goal information; the policy must learn the task motion.
    """
    if actions.shape != ee_pos_local.shape or actions.ndim != 2 or actions.shape[-1] != 3:
        raise ValueError("PPO actions and EE positions must both have shape (num_envs, 3).")
    minimum = actions.new_tensor(POLICY_INTERFACE["workspace_min"])
    maximum = actions.new_tensor(POLICY_INTERFACE["workspace_max"])
    target = ee_pos_local + actions.clamp(-1.0, 1.0) * POLICY_INTERFACE["action_scale_m"]
    poses = actions.new_zeros((actions.shape[0], 8))
    poses[:, :3] = target.clamp(min=minimum, max=maximum)
    poses[:, 3] = 1.0
    poses[:, 7] = POLICY_INTERFACE["fixed_gripper"]
    return poses


def load_run_config(checkpoint: Path) -> dict:
    """Reject weights without the matching saved PPO task and interface contract."""
    if not checkpoint.is_file():
        raise ValueError(f"Checkpoint does not exist: {checkpoint}")
    metadata = json.loads((checkpoint.parent / "run.json").read_text())
    interface = metadata.get("interface", {})
    if interface != policy_interface(
        interface.get("embodiment", "ee"),
        interface.get("scenario", "press_button"),
        policy_body_rate_actions=interface.get("policy_body_rate_actions", True),
        requested_history=interface.get("requested_history", False),
        smoothness_source=interface.get("smoothness_source", "applied"),
        attitude_controller=interface.get("attitude_controller", "pd"),
        reference_mode=interface.get("reference_mode", "stationary"),
        goal_period_curriculum=interface.get("reference", {}).get("period_curriculum"),
    ):
        raise ValueError("Checkpoint interface does not match a supported PPO task/profile.")
    schedule = interface.get("reference", {}).get("period_curriculum")
    if schedule is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        metadata["evaluation_goal_period_s"] = goal_period_at_iteration(schedule, int(state["iter"]))
    return metadata
