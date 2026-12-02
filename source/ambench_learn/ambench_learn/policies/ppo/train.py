# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Train state-based PPO on Press Button or non-contact wipe tracking."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import traceback
from datetime import datetime
from pathlib import Path

from isaaclab.app import AppLauncher

from ambench_learn.policies.ppo.curriculum import make_goal_period_curriculum
from ambench_learn.policies.ppo.interface import (
    CRASH_RULE_FIELDS,
    SCENARIOS,
    TASKS,
    add_perturbation_args,
    load_run_config,
    perturbation_config,
    policy_interface,
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", choices=SCENARIOS, default="press_button")
parser.add_argument("--embodiment", choices=tuple(TASKS), default="ua_quad")
parser.add_argument("--num-envs", type=int, default=4)
parser.add_argument("--iterations", type=int, default=500, help="Number of additional iterations when resuming.")
initialization = parser.add_mutually_exclusive_group()
initialization.add_argument(
    "--resume", type=Path, default=None, help="Restore policy, normalization and optimizer state."
)
initialization.add_argument(
    "--init-checkpoint",
    type=Path,
    default=None,
    help="Initialize weights/normalization for a new reference stage; reset optimizer and iteration count.",
)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--episode-length-s", type=float, default=20.0)
parser.add_argument("--output-dir", type=Path, default=None)
parser.add_argument("--rollout-steps", type=int, default=24)
parser.add_argument("--gamma", type=float, default=0.999)
parser.add_argument(
    "--no-body-rate-actions",
    action="store_true",
    help="Use acceleration/yaw/arm policy actions with zero rate feedforward.",
)
parser.add_argument("--requested-history", action="store_true", help="Append clipped request history for wipe UAQuad.")
parser.add_argument("--smoothness-source", choices=("applied", "requested"), default="applied")
parser.add_argument("--attitude-controller", choices=("pd", "indi"), default="pd")
parser.add_argument("--reference-mode", choices=("stationary", "trajectory"), default="stationary")
parser.add_argument(
    "--goal-period-curriculum",
    type=float,
    nargs=2,
    default=None,
    metavar=("START_S", "END_S"),
    help="Linearly decrease the goal cycle over this run's iterations, e.g. 30 15.",
)
network = parser.add_mutually_exclusive_group()
network.add_argument("--network-width", type=int, default=None, help="Override with two equal-width hidden layers.")
network.add_argument("--hidden-dims", type=int, nargs="+", default=None)
parser.add_argument("--learning-rate", type=float, default=1e-4)
parser.add_argument("--lr-schedule", choices=("fixed", "adaptive"), default="fixed")
add_perturbation_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.num_envs < 1 or args_cli.iterations < 1 or args_cli.episode_length_s <= 0:
    parser.error("Environment count, iteration count, and episode length must be positive.")
hidden_dims = args_cli.hidden_dims or (
    [args_cli.network_width] * 2 if args_cli.network_width is not None else [512, 256, 128]
)
if args_cli.rollout_steps < 4 or min(hidden_dims) < 1 or not 0.0 < args_cli.gamma < 1.0:
    parser.error("Rollout steps must be >= 4, network width positive, and gamma between 0 and 1.")
if not 0.0 < args_cli.learning_rate <= 1.0:
    parser.error("Learning rate must be finite and in (0, 1].")
if (args_cli.num_envs * args_cli.rollout_steps) % 4:
    parser.error("The rollout batch must be divisible by the four PPO minibatches.")
try:
    resume_config = load_run_config(args_cli.resume.expanduser().resolve()) if args_cli.resume is not None else None
    goal_period_curriculum = None
    if resume_config is not None:
        goal_period_curriculum = resume_config["interface"].get("reference", {}).get("period_curriculum")
        if args_cli.goal_period_curriculum is not None:
            if goal_period_curriculum is None or list(args_cli.goal_period_curriculum) != [
                goal_period_curriculum["start_period_s"],
                goal_period_curriculum["end_period_s"],
            ]:
                raise ValueError("Resume preserves the saved curriculum. Use --init-checkpoint for a new schedule.")
    elif args_cli.goal_period_curriculum is not None:
        goal_period_curriculum = make_goal_period_curriculum(*args_cli.goal_period_curriculum, args_cli.iterations)
    interface = policy_interface(
        args_cli.embodiment,
        args_cli.task,
        policy_body_rate_actions=not args_cli.no_body_rate_actions,
        requested_history=args_cli.requested_history,
        smoothness_source=args_cli.smoothness_source,
        attitude_controller=args_cli.attitude_controller,
        reference_mode=args_cli.reference_mode,
        goal_period_curriculum=goal_period_curriculum,
    )
    perturbations = perturbation_config(args_cli)
    if args_cli.init_checkpoint is not None:
        args_cli.init_checkpoint = args_cli.init_checkpoint.expanduser().resolve()
        source_interface = load_run_config(args_cli.init_checkpoint)["interface"]
        source_contract, target_contract = copy.deepcopy(source_interface), copy.deepcopy(interface)
        for contract in (source_contract, target_contract):
            contract.pop("version", None)
            contract.pop("reference_mode", None)
            if "reference" in contract:
                contract["reference"].pop("mode", None)
                contract["reference"].pop("period_s", None)
                contract["reference"].pop("period_curriculum", None)
        if source_contract != target_contract:
            raise ValueError(
                "Initialization may change only the reference mode or period; preserve all other interface settings."
            )
    if args_cli.resume is not None:
        args_cli.resume = args_cli.resume.expanduser().resolve()
        resume_config = load_run_config(args_cli.resume)
        expected = {
            "interface": interface,
            "num_envs": args_cli.num_envs,
            "seed": args_cli.seed,
            "episode_length_s": args_cli.episode_length_s,
            "perturbations": perturbations,
        }
        for name, value in expected.items():
            if resume_config.get(name) != value:
                raise ValueError(f"Resume must preserve saved {name}; pass the original training settings.")
except ValueError as error:
    parser.error(str(error))
output_dir = args_cli.output_dir or Path("outputs/ppo") / args_cli.task / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
output_dir = output_dir.expanduser().resolve()
if output_dir.exists() and any(output_dir.iterdir()):
    parser.error(f"Output directory must be empty: {output_dir}")
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch

from ambench_learn.policies.ppo.runner import LoggedOnPolicyRunner
from ambench_learn.policies.ppo.runtime import (
    PPOVecEnv,
    make_env,
    runner_config,
)


def main() -> None:
    env = None
    try:
        env = make_env(
            num_envs=args_cli.num_envs,
            device=args_cli.device,
            seed=args_cli.seed,
            episode_length_s=args_cli.episode_length_s,
            embodiment=args_cli.embodiment,
            scenario=args_cli.task,
            policy_body_rate_actions=not args_cli.no_body_rate_actions,
            requested_history=args_cli.requested_history,
            smoothness_source=args_cli.smoothness_source,
            attitude_controller=args_cli.attitude_controller,
            reference_mode=args_cli.reference_mode,
            reference_period_s=goal_period_curriculum["start_period_s"] if goal_period_curriculum else 6.0,
            crash_rules=resume_config.get("crash_rules") if resume_config else None,
            **perturbations,
        )
        env = PPOVecEnv(env)
        cfg = runner_config(
            scenario=args_cli.task,
            rollout_steps=args_cli.rollout_steps,
            gamma=args_cli.gamma,
            hidden_dims=hidden_dims,
            learning_rate=args_cli.learning_rate,
            lr_schedule=args_cli.lr_schedule,
        )
        cfg.update(
            seed=args_cli.seed,
            device=args_cli.device,
            max_iterations=args_cli.iterations,
            experiment_name=args_cli.task,
        )
        if resume_config is not None:
            for name, value in cfg.items():
                if name not in ("device", "max_iterations") and resume_config["runner_cfg"].get(name) != value:
                    raise ValueError(f"Resume must preserve saved runner setting: {name}")
        metadata = {
            "interface": interface,
            "runner_cfg": cfg,
            "episode_length_s": args_cli.episode_length_s,
            "num_envs": args_cli.num_envs,
            "seed": args_cli.seed,
            "perturbations": perturbations,
            "crash_rules": {name: getattr(env.cfg, name) for name in CRASH_RULE_FIELDS},
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        runner = LoggedOnPolicyRunner(env, copy.deepcopy(cfg), log_dir=str(output_dir), device=args_cli.device)
        start_iteration = 0
        if args_cli.init_checkpoint is not None:
            runner.load(str(args_cli.init_checkpoint), load_optimizer=False, map_location=args_cli.device)
            runner.current_learning_iteration = 0
            metadata["initialization"] = {
                "checkpoint": str(args_cli.init_checkpoint),
                "optimizer_restored": False,
            }
            print(f"Initializing new {args_cli.reference_mode} stage from {args_cli.init_checkpoint}", flush=True)
        if args_cli.resume is not None:
            runner.load(str(args_cli.resume), load_optimizer=True, map_location=args_cli.device)
            # RSL-RL saves the last completed zero-based index.
            runner.current_learning_iteration += 1
            start_iteration = runner.current_learning_iteration
            metadata["resume"] = {
                "checkpoint": str(args_cli.resume),
                "start_iteration": start_iteration,
                "additional_iterations": args_cli.iterations,
                "optimizer_restored": True,
            }
            print(
                f"Resuming {args_cli.resume} at iteration {start_iteration}; "
                f"training {args_cli.iterations} additional iterations with optimizer state restored.",
                flush=True,
            )
        if goal_period_curriculum is not None:
            env.configure_goal_period_curriculum(goal_period_curriculum, start_iteration, cfg["num_steps_per_env"])
        (output_dir / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
        initial = torch.cat([parameter.detach().flatten().clone() for parameter in runner.alg.policy.parameters()])
        initial_hash = hashlib.sha256(initial.cpu().numpy().tobytes()).hexdigest()
        (output_dir / "initial_parameters.json").write_text(json.dumps({"sha256": initial_hash}, indent=2) + "\n")
        runner.learn(num_learning_iterations=args_cli.iterations)
        final = torch.cat([parameter.detach().flatten() for parameter in runner.alg.policy.parameters()])
        if not torch.isfinite(final).all():
            raise RuntimeError("PPO produced non-finite parameters.")
        runner.save(str(output_dir / "model_final.pt"))
        summary = {
            "iterations": args_cli.iterations,
            "start_iteration": start_iteration,
            "total_iterations": start_iteration + args_cli.iterations,
            "transitions": args_cli.iterations * cfg["num_steps_per_env"] * args_cli.num_envs,
            "initial_parameter_sha256": initial_hash,
            "parameter_change_l2": torch.linalg.vector_norm(final - initial).item(),
        }
        (output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Saved PPO checkpoint: {output_dir / 'model_final.pt'}", flush=True)
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        traceback.print_exc()
        simulation_app.app.post_quit(130 if isinstance(error, KeyboardInterrupt) else 1)
        raise
    finally:
        simulation_app.close()
