# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Isaac Lab/RSL-RL adapter. Import only after launching Isaac Sim."""

from __future__ import annotations

import gymnasium as gym
import torch
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
    RslRlVecEnvWrapper,
)

from ambench.controllers.control_pipeline import ManipulatorAccelerationPipeline
from ambench.tasks.base.base_env import BaseEnv
from ambench.tasks.base.robot_profiles import (
    EE_ABS_PID,
    UA_QUAD_ACCELERATION,
    UA_QUAD_ACCELERATION_INDI_POSE_RATES,
    UA_QUAD_ACCELERATION_POSE_RATES,
)
from ambench.tasks.press_button.press_button_env import (
    PressButtonRL,
    PressButtonWholeBodyRL,
)
from ambench.tasks.press_button.press_button_env_cfg import (
    PressButtonEnvEERLCfg,
    PressButtonEnvUAQuadWholeBodyRLCfg,
)
from ambench.tasks.wipe_window.wipe_window_tracking_env import WipeWindowTrackingRL
from ambench.tasks.wipe_window.wipe_window_tracking_env_cfg import (
    WipeWindowTrackingEERLCfg,
    WipeWindowTrackingRLCfg,
)
from ambench_learn.eval.common import make_scene_camera_cfg
from ambench_learn.policies.ppo.curriculum import goal_period_at_iteration
from ambench_learn.policies.ppo.interface import (
    CRASH_RULE_FIELDS,
    policy_interface,
    position_actions,
    whole_body_policy_actions,
)


def make_env(
    *,
    num_envs: int,
    device: str,
    seed: int,
    episode_length_s: float,
    camera_names: list[str] | None = None,
    wind_force_max: float = 0.0,
    push_velocity_max: float = 0.0,
    wind_interval_s: tuple[float, float] = (1.0, 3.0),
    push_interval_s: tuple[float, float] = (2.0, 5.0),
    embodiment: str = "ee",
    scenario: str = "press_button",
    crash_rules: dict | None = None,
    policy_body_rate_actions: bool = True,
    requested_history: bool = False,
    smoothness_source: str = "applied",
    attitude_controller: str = "pd",
    reference_mode: str = "stationary",
    reference_period_s: float = 6.0,
) -> BaseEnv:
    """Construct the RL specialization without changing benchmark registrations."""
    choices = {
        ("press_button", "ee"): (PressButtonEnvEERLCfg, EE_ABS_PID, PressButtonRL),
        ("press_button", "ua_quad"): (PressButtonEnvUAQuadWholeBodyRLCfg, UA_QUAD_ACCELERATION, PressButtonWholeBodyRL),
        ("wipe_window_tracking", "ee"): (WipeWindowTrackingEERLCfg, EE_ABS_PID, WipeWindowTrackingRL),
        ("wipe_window_tracking", "ua_quad"): (
            WipeWindowTrackingRLCfg,
            UA_QUAD_ACCELERATION_POSE_RATES,
            WipeWindowTrackingRL,
        ),
    }
    if (scenario, embodiment) not in choices:
        raise ValueError(f"Unsupported PPO task/profile: {scenario}/{embodiment}")
    if crash_rules is not None and set(crash_rules) - set(CRASH_RULE_FIELDS):
        raise ValueError("Checkpoint contains unsupported crash-rule settings.")
    interface = policy_interface(
        embodiment,
        scenario,
        policy_body_rate_actions=policy_body_rate_actions,
        requested_history=requested_history,
        smoothness_source=smoothness_source,
        attitude_controller=attitude_controller,
        reference_mode=reference_mode,
    )
    cfg_type, profile, env_type = choices[scenario, embodiment]
    if attitude_controller == "indi":
        profile = UA_QUAD_ACCELERATION_INDI_POSE_RATES
    task_options = (
        {
            "reference_mode": reference_mode,
            "reference_period_s": reference_period_s,
            "policy_body_rate_actions": policy_body_rate_actions,
            "requested_history": requested_history,
            "smoothness_source": smoothness_source,
        }
        if scenario == "wipe_window_tracking"
        else {}
    )
    cfg = cfg_type(
        **({"robot_profile": profile.copy()} if attitude_controller == "indi" else {}),
        **task_options,
        wind_force_max=wind_force_max,
        push_velocity_max=push_velocity_max,
        wind_interval_s=tuple(wind_interval_s),
        push_interval_s=tuple(push_interval_s),
        **(crash_rules or {}),
    )
    if cfg.observation_space != interface["observation_dim"]:
        raise ValueError("Robot observation dimensions do not match the PPO interface.")
    cfg.scene.num_envs = num_envs
    cfg.sim.device = device
    cfg.seed = seed
    cfg.episode_length_s = episode_length_s
    if camera_names:
        cfg.robot_profile.ee_camera = profile.ee_camera
        if "base_camera" in camera_names:
            cfg.robot_profile.base_camera = profile.base_camera
        if "scene_camera" in camera_names:
            cfg.scene_camera_cfg = make_scene_camera_cfg()
    return env_type(cfg)


def runner_config(
    *,
    scenario: str = "press_button",
    rollout_steps: int = 24,
    gamma: float = 0.999,
    hidden_dims: list[int] | None = None,
    learning_rate: float = 1e-4,
    lr_schedule: str = "fixed",
) -> dict:
    """Return PPO with the paper's MLP shape and explicit optimizer controls."""
    return RslRlOnPolicyRunnerCfg(
        seed=0,
        num_steps_per_env=rollout_steps,
        max_iterations=500,
        save_interval=50,
        experiment_name="press_button",
        obs_groups={"policy": ["policy"], "critic": ["critic" if scenario == "wipe_window_tracking" else "policy"]},
        policy=RslRlPpoActorCriticCfg(
            init_noise_std=0.35,
            noise_std_type="log",
            actor_obs_normalization=True,
            critic_obs_normalization=True,
            actor_hidden_dims=hidden_dims or [512, 256, 128],
            critic_hidden_dims=hidden_dims or [512, 256, 128],
            activation="elu",
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.005,
            num_learning_epochs=4,
            num_mini_batches=4,
            learning_rate=learning_rate,
            schedule=lr_schedule,
            gamma=gamma,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
    ).to_dict()


class PPOVecEnv(RslRlVecEnvWrapper):
    """Expose normalized whole-body commands or oracle EE position updates."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self.goal_period_curriculum = None
        self.curriculum_start_iteration = 0
        self.curriculum_step_count = 0
        self.curriculum_rollout_steps = 0
        self.whole_body = isinstance(self.unwrapped.control_pipeline, ManipulatorAccelerationPipeline)
        self.num_actions = (
            self.unwrapped.cfg.policy_action_dim
            if isinstance(self.unwrapped, WipeWindowTrackingRL)
            else 11 if self.whole_body else 3
        )

    def configure_goal_period_curriculum(self, schedule: dict, start_iteration: int, rollout_steps: int) -> None:
        """Bind the training rollout clock to an absolute saved iteration schedule."""
        if not isinstance(self.unwrapped, WipeWindowTrackingRL) or self.unwrapped.cfg.reference_mode != "trajectory":
            raise ValueError("Goal-period curriculum requires wipe trajectory tracking.")
        if rollout_steps <= 0 or start_iteration < 0:
            raise ValueError("Invalid curriculum rollout clock.")
        self.goal_period_curriculum = schedule
        self.curriculum_start_iteration = start_iteration
        self.curriculum_step_count = 0
        self.curriculum_rollout_steps = rollout_steps
        self.unwrapped.set_reference_period(goal_period_at_iteration(schedule, start_iteration))

    @property
    def action_space(self) -> gym.Space:
        return gym.vector.utils.batch_space(gym.spaces.Box(-1.0, 1.0, shape=(self.num_actions,)), self.num_envs)

    def step(self, actions: torch.Tensor) -> tuple:
        if actions.shape != (self.num_envs, self.num_actions) or not torch.isfinite(actions).all():
            raise ValueError("PPO actions must be finite and match the selected profile's action dimensions.")
        if self.goal_period_curriculum is not None and self.curriculum_step_count % self.curriculum_rollout_steps == 0:
            iteration = self.curriculum_start_iteration + self.curriculum_step_count // self.curriculum_rollout_steps
            self.unwrapped.set_reference_period(goal_period_at_iteration(self.goal_period_curriculum, iteration))
        if isinstance(self.unwrapped, WipeWindowTrackingRL):
            self.unwrapped.previous_requested_commands.copy_(self.unwrapped.policy_actions)
            self.unwrapped.policy_actions.copy_(actions.clamp(-1.0, 1.0))
        if self.whole_body:
            if not isinstance(self.unwrapped, WipeWindowTrackingRL):
                raise ValueError("Safety filter requires wipe tracking.")

            state = self.unwrapped.robot.data.body_link_state_w
            window = self.unwrapped.window_object.data.root_pos_w
            ground = self.unwrapped.scene.env_origins

            margin = 0.2
            lam = 3.0

            tau = 0.15
            a_brake = 2.0

            vx = state[:, :, 7].clamp_min(0)
            vz = (-state[:, :, 9]).clamp_min(0)

            buffer_window = vx*tau + vx.square()/(2*a_brake)
            buffer_ground = vz*tau + vz.square()/(2*a_brake)

            h_window = window[:, None, 0] - state[:, :, 0] - margin - buffer_window
            h_ground = state[:, :, 2] - ground[:, None, 2] - margin - buffer_ground

            stopping_violation = (
                (h_window < 0).any(dim=1) |
                (h_ground < 0).any(dim=1)
            ).float().mean()

            ax_max = (lam**2 * h_window - 2*lam*state[:, :, 7]).amin(dim=1)
            az_min = (-lam**2 * h_ground - 2*lam*state[:, :, 9]).amax(dim=1)

            nominal = actions.clamp(-1, 1)
            safe = actions.clone()

            safe[:, 0] = torch.minimum(
                4*nominal[:, 0], ax_max
            ).clamp(-4, 4) / 4

            safe[:, 2] = torch.maximum(
                3*nominal[:, 2], az_min
            ).clamp(-3, 3) / 3

            intervention = (
                (safe[:, [0, 2]] - nominal[:, [0, 2]])
                .abs().amax(dim=1) > 1e-6
            ).float().mean()

            infeasible = (
                (ax_max < -4) | (az_min > 3)
            ).float().mean()

            commands = whole_body_policy_actions(
                safe, policy_body_rate_actions=getattr(self.unwrapped.cfg, "policy_body_rate_actions", True)
            )
            critical = (
                (h_window < 0).any(dim=1) |
                (h_ground < 0).any(dim=1) |
                (ax_max < -4) |
                (az_min > 3)
            )

            rate_override = (
                critical &
                (commands[:, 3:6].abs().amax(dim=1) > 1e-6)
            ).float().mean()

            commands[:, 3:6] = torch.where(
                critical[:, None],
                torch.zeros_like(commands[:, 3:6]),
                commands[:, 3:6]
            )
        else:
            ee_pos = self.unwrapped.robot.data.body_link_pos_w[:, self.unwrapped.ee_link_idx]
            commands = position_actions(actions, ee_pos - self.unwrapped.scene.env_origins)
        observations, rewards, dones, extras = super().step(commands)
        if any(not torch.isfinite(value).all() for value in observations.values()) or not torch.isfinite(rewards).all():
            raise FloatingPointError("Non-finite simulator observations or rewards during PPO rollout.")
        if self.goal_period_curriculum is not None:
            schedule = self.goal_period_curriculum
            period = self.unwrapped.cfg.reference_period_s
            extras["log"]["Curriculum/goal_period_s"] = rewards.new_tensor(period)
            iteration = self.curriculum_start_iteration + self.curriculum_step_count // self.curriculum_rollout_steps
            progress = max(0.0, min(1.0, iteration / schedule["end_iteration"]))
            extras["log"]["Curriculum/progress"] = rewards.new_tensor(progress)
            self.curriculum_step_count += 1
        if self.whole_body:
            extras["log"]["Safety/intervention_fraction"] = intervention
            extras["log"]["Safety/infeasible_fraction"] = infeasible
            extras["log"]["Safety/stopping_margin_violation_fraction"] = stopping_violation
            extras["log"]["Safety/body_rate_override_fraction"] = rate_override
        extras["log"]["Control/action_clip_fraction"] = (actions.abs() > 1.0).float().mean()
        extras.update({name: value.clone() for name, value in self.unwrapped.episode_outcomes.items()})
        return observations, rewards, dones, extras


# Preserve imports used by existing Press Button scripts and local checks.
PressButtonPPOVecEnv = PPOVecEnv


def evaluation_observations(env: BaseEnv) -> dict:
    """Expose robot state to the common tracking evaluator for either PPO task."""
    ee = env.robot.data.body_link_state_w[:, env.ee_link_idx]
    base = env.robot.data.body_link_state_w[:, env.base_link_idx]
    values = {
        "ee_pos": ee[:, :3] - env.scene.env_origins,
        "ee_quat": ee[:, 3:7],
        "ee_lin_vel": ee[:, 7:10],
        "ee_ang_vel": ee[:, 10:13],
        "base_pos": base[:, :3] - env.scene.env_origins,
        "base_quat": base[:, 3:7],
        "base_lin_vel": base[:, 7:10],
        "base_ang_vel": base[:, 10:13],
        "gripper_width": env.robot.data.joint_pos[:, env.gripper_joint_ids].sum(dim=-1, keepdim=True),
    }
    if env.arm_joint_ids:
        values.update(
            arm_joint_pos=env.robot.data.joint_pos[:, env.arm_joint_ids],
            arm_joint_vel=env.robot.data.joint_vel[:, env.arm_joint_ids],
        )
    return {"policy": [{name: value[i] for name, value in values.items()} for i in range(env.num_envs)]}
