# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Evaluate a saved PPO checkpoint with deterministic actions."""

from __future__ import annotations

import argparse
import copy
import time
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

from ambench_learn.eval.common import (
    add_common_eval_args,
    build_common_eval_metadata,
    resolve_eval_output_dir,
    validate_common_eval_args,
    validate_video_camera_names,
)
from ambench_learn.policies.ppo.interface import (
    add_perturbation_args,
    load_run_config,
    perturbation_config,
    termination_reason,
)

parser = argparse.ArgumentParser(description=__doc__)
add_common_eval_args(parser)
AppLauncher.add_app_launcher_args(parser)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument(
    "--stochastic", action="store_true", help="Sample the saved action distribution instead of its mean."
)
add_perturbation_args(parser)
args_cli = parser.parse_args()
try:
    args_cli.checkpoint = args_cli.checkpoint.expanduser().resolve()
    run_config = load_run_config(args_cli.checkpoint)
    interface = run_config["interface"]
    args_cli.task = args_cli.task or interface["task"]
    validate_common_eval_args(args_cli)
    if args_cli.task != interface["task"] or args_cli.num_envs != 1 or args_cli.disturbance:
        raise ValueError(
            "PPO requires the checkpoint's task and one evaluation environment. "
            "Use --wind-force-max and --push-velocity-max instead of the --disturbance bundle."
        )
    perturbations = perturbation_config(args_cli, run_config.get("perturbations"))
except (ValueError, OSError) as error:
    parser.error(str(error))
args_cli.enable_cameras = args_cli.save_video
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
from rsl_rl.runners import OnPolicyRunner

from ambench_learn.eval.run import EvalRun
from ambench_learn.policies.ppo.runtime_safe import (
    PPOVecEnv,
    evaluation_observations,
    make_env,
)


def main() -> None:
    env = None
    eval_run = None
    start = time.perf_counter()
    status = "failed"
    failure = None
    video_folder = None
    try:
        output_dir = resolve_eval_output_dir(policy="ppo", task=args_cli.task, output_dir=args_cli.output_dir)
        episode_length_s = args_cli.episode_length_s or run_config["episode_length_s"]
        seed = args_cli.seed if args_cli.seed is not None else run_config["seed"]
        env = make_env(
            num_envs=1,
            device=args_cli.device,
            seed=seed,
            episode_length_s=episode_length_s,
            camera_names=args_cli.video_camera_names if args_cli.save_video else None,
            embodiment=interface["embodiment"],
            scenario=interface.get("scenario", "press_button"),
            crash_rules=run_config.get("crash_rules"),
            policy_body_rate_actions=interface.get("policy_body_rate_actions", True),
            requested_history=interface.get("requested_history", False),
            smoothness_source=interface.get("smoothness_source", "applied"),
            attitude_controller=interface.get("attitude_controller", "pd"),
            reference_mode=interface.get("reference_mode", "stationary"),
            reference_period_s=run_config.get("evaluation_goal_period_s", 6.0),
            **perturbations,
        )
        if args_cli.save_video:
            from ambench.recording import RecordVideo
            validate_video_camera_names(env, args_cli.video_camera_names)
            video_folder = output_dir / "videos"
            env = RecordVideo(
                env,
                video_folder=str(video_folder),
                camera_names=args_cli.video_camera_names,
                fps=30,
                frame_skip=4,
                output_format="mp4",
            )
        env = PPOVecEnv(env)
        runner = OnPolicyRunner(env, copy.deepcopy(run_config["runner_cfg"]), device=args_cli.device)
        runner.load(str(args_cli.checkpoint), load_optimizer=False, map_location=args_cli.device)
        policy = runner.get_inference_policy(device=args_cli.device)
        eval_run = EvalRun(
            output_dir=output_dir,
            policy="PPO",
            task=args_cli.task,
            policy_source=args_cli.checkpoint,
            requested_rollouts=args_cli.num_rollouts,
            num_envs=1,
            action_semantics=None if interface["embodiment"] == "ua_quad" else "ee_absolute",
            action_representation=interface["action_representation"],
            metadata={
                **build_common_eval_metadata(args_cli, output_dir=output_dir),
                "Policy Hz": interface["policy_hz"],
                "Embodiment": interface["embodiment"],
                "Episode length (s)": episode_length_s,
                "Evaluation seed": seed,
                "Perturbations": perturbations,
                "Stochastic actions": args_cli.stochastic,
                "Safety filter": True,
                "Safety filter version": "v3",
                "Critical body-rate override": True,
                "Safety response delay (s)": 0.15,
                "Safety braking acceleration (m/s^2)": 2.0,
                "Safety margin (m)": 0.2,
                "Safety lambda": 3.0,
            },
        )
        eval_run.print_startup()
        with torch.inference_mode():
            for rollout_idx in range(args_cli.num_rollouts):
                env.seed(seed + rollout_idx)
                observations, _ = env.reset()
                eval_run.start_rollout(rollout_idx)
                total_reward = 0.0
                metric_sums = {}
                for step in range(1, env.max_episode_length + 1):
                    if not simulation_app.is_running():
                        status = "stopped"
                        return
                    raw_obs = evaluation_observations(env.unwrapped)
                    eval_run.record_timestep(env=env, raw_obs=raw_obs, rollout_idx=rollout_idx, timestep=step - 1)
                    actions = runner.alg.policy.act(observations) if args_cli.stochastic else policy(observations)
                    observations, reward, done, extras = env.step(actions)
                    for name in (
                        "Safety/intervention_fraction",
                        "Safety/infeasible_fraction",
                        "Safety/stopping_margin_violation_fraction",
                        "Safety/body_rate_override_fraction",
                        "Task/target_distance_m",
                        "Control/action_clip_fraction",
                        "Control/requested_joint_step_l1",
                        "Control/applied_joint_step_l1",
                    ):
                        if name in extras["log"]:
                            metric_sums[name] = metric_sums.get(name, 0.0) + extras["log"][name].item()
                    total_reward += reward[0].item()
                    eval_run.print_progress(
                        step=step,
                        reward=reward[0].item(),
                        rollout_batch=str(rollout_idx + 1),
                        progress_every=args_cli.progress_every,
                    )
                    if done[0].item():
                        success = extras["success"][0].item()
                        record = eval_run.finish_rollout(
                            rollout_idx,
                            success=success,
                            executed_steps=step,
                            subtask_completion=None,
                            termination_reason=termination_reason(extras),
                            extra={
                                "episode_return": total_reward,
                                "crash": extras["crash"][0].item(),
                                "mean_step_metrics": {name: value / step for name, value in metric_sums.items()},
                            },
                        )
                        eval_run.print_rollout_finished(record, total=args_cli.num_rollouts)
                        break
                else:
                    raise RuntimeError("Episode did not terminate within its configured horizon.")
        status = "completed"
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    except Exception as error:
        failure = str(error)
        raise
    finally:
        if env is not None:
            env.close()
        if eval_run is not None:
            eval_run.finish(
                eval_wall_time_s=time.perf_counter() - start,
                video_folder=video_folder,
                status=status,
                error=failure,
            )


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        traceback.print_exc()
        simulation_app.app.post_quit(130 if isinstance(error, KeyboardInterrupt) else 1)
        raise
    finally:
        simulation_app.close()
