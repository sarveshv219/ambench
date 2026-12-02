# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Explicit PPO profiles for non-contact wipe pose control."""

import isaaclab.envs.mdp as mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from ambench.tasks.base.base_env_cfg import BaseEnvCfg
from ambench.tasks.base.robot_profiles import (
    EE_ABS_PID,
    UA_QUAD_ACCELERATION_POSE_RATES,
)

from .wipe_window_env_cfg import WipeWindowEnvDefaultCfg
from .wipe_window_tracking_events import sample_tracking_wind


@configclass
class WipeWindowTrackingEventCfg:
    randomize_window_pose = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("window_object"),
        },
    )


@configclass
class WipeWindowTrackingRLCfg(BaseEnvCfg):
    """Near-goal UAQuad pose control; benchmark contact wiping is a later stage."""

    robot_profile = UA_QUAD_ACCELERATION_POSE_RATES
    policy_body_rate_actions: bool = True
    reference_mode: str = "stationary"
    reference_period_s: float = 6.0
    requested_history: bool = False
    smoothness_source: str = "applied"
    policy_action_dim: int = 11
    initial_base_position: tuple[float, float, float] = (1.0, 0.0, 1.3)
    window_object_cfg = WipeWindowEnvDefaultCfg(robot_profile=UA_QUAD_ACCELERATION_POSE_RATES).window_object_cfg.copy()
    events = WipeWindowTrackingEventCfg()
    episode_length_s = 20.0
    enable_saturation = True
    crash_penalty: float = 20.0
    crash_contact_force_n: float = 1.0
    min_ee_height: float | None = None
    min_upright_cos: float = 0.5
    failure_position_min: tuple[float, float, float] = (-0.5, -1.75, 0.0)
    failure_position_max: tuple[float, float, float] = (2.6, 1.75, 2.0)
    crash_contact_body_names = (
        "base_link",
        "arm_base_link",
        "arm_link1_yaw_link",
        "arm_link2_pitch_link",
        "arm_link3_pitch_link",
        "arm_link4_pitch_link",
        "ee_link",
        "manipulation_lfinger_link",
        "manipulation_rfinger_link",
    )
    wind_force_max: float = 0.0
    push_velocity_max: float = 0.0
    wind_interval_s: tuple[float, float] = (1.0, 3.0)
    push_interval_s: tuple[float, float] = (2.0, 5.0)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.reference_mode not in ("stationary", "trajectory"):
            raise ValueError("Reference mode must be stationary or trajectory.")
        self.robot_profile = self.robot_profile.replace(ee_camera=None, base_camera=None)
        self.robot_profile.robot.asset.init_state.pos = self.initial_base_position
        self.robot_profile.robot.asset.spawn.activate_contact_sensors = True
        if not self.policy_body_rate_actions:
            if not self.robot_profile.robot.arm_joint_names:
                raise ValueError("Disabling policy body-rate actions requires the UAQuad profile.")
            self.policy_action_dim = 4 + len(self.robot_profile.robot.arm_joint_names)
        self.observation_space = 35 + 2 * len(self.robot_profile.robot.arm_joint_names) + self.policy_action_dim
        if self.smoothness_source not in ("applied", "requested"):
            raise ValueError("Smoothness source must be applied or requested.")
        if (
            self.requested_history or self.smoothness_source != "applied"
        ) and not self.robot_profile.robot.arm_joint_names:
            raise ValueError("Requested-command experiments require the UAQuad profile.")
        if self.smoothness_source == "requested" and not self.requested_history:
            raise ValueError("Requested smoothness requires requested-command history observations.")
        if self.requested_history:
            self.observation_space += self.policy_action_dim
        self.state_space = self.observation_space + 9
        self.sim.dt = 1 / 300
        self.decimation = self.sim.render_interval = 2
        if self.wind_force_max > 0:
            self.events.sample_wind = EventTerm(
                func=sample_tracking_wind, mode="reset", params={"max_force_n": self.wind_force_max}
            )
            self.events.wind_gust = EventTerm(
                func=sample_tracking_wind,
                mode="interval",
                interval_range_s=self.wind_interval_s,
                params={"max_force_n": self.wind_force_max},
            )
        if self.push_velocity_max > 0:
            self.events.push_robot = EventTerm(
                func=mdp.push_by_setting_velocity,
                mode="interval",
                interval_range_s=self.push_interval_s,
                params={
                    "asset_cfg": SceneEntityCfg("robot"),
                    "velocity_range": {
                        axis: (-self.push_velocity_max, self.push_velocity_max) for axis in ("x", "y", "z")
                    },
                },
            )


@configclass
class WipeWindowTrackingEERLCfg(WipeWindowTrackingRLCfg):
    """Floating EE oracle using the same stationary goals and tracking criteria."""

    robot_profile = EE_ABS_PID
    policy_action_dim = 3
    initial_base_position = (1.4, 0.0, 1.0)
    crash_contact_body_names = ("ee_link", "manipulation_lfinger_link", "manipulation_rfinger_link")
