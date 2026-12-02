# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Play a PPO checkpoint in a Viser browser viewer."""

from __future__ import annotations

import argparse
import copy
import math
import queue
import time
import traceback
from pathlib import Path

import viser
from isaaclab.app import AppLauncher

from ambench_learn.policies.ppo.interface import (
    add_perturbation_args,
    load_run_config,
    perturbation_config,
    termination_reason,
)


def parse_goal_period(value: str) -> float:
    """Parse the supported interactive goal-cycle duration."""
    period = float(value)
    if not math.isfinite(period) or not 3.0 <= period <= 30.0:
        raise argparse.ArgumentTypeError("Goal period must be between 3 and 30 seconds.")
    return period


def parse_play_args() -> tuple[argparse.Namespace, Path, dict, dict]:
    """Resolve playback options and checkpoint settings before launching Isaac Lab."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    # AppLauncher pre-parses argv. Add its options before required playback
    # arguments so --help works without supplying a checkpoint.
    AppLauncher.add_app_launcher_args(parser)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--fps", type=int, default=30, help="Browser scene update frequency; physics timing is unchanged."
    )
    parser.add_argument("--speed", type=float, default=1.0, help="Simulation playback speed relative to wall time.")
    parser.add_argument(
        "--goal-period-s",
        type=parse_goal_period,
        default=None,
        help="Wiping cycle duration in simulated seconds (3–30).",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--episode-length-s", type=float, default=None)
    parser.add_argument(
        "--autoplay", action="store_true", help="Start stepping immediately instead of waiting for Run."
    )
    parser.add_argument("--loop", action="store_true", help="Continue after automatic episode reset.")
    parser.add_argument(
        "--max-steps", type=int, default=0, help="Exit after this many policy steps; zero runs indefinitely."
    )
    add_perturbation_args(parser)
    parser.set_defaults(headless=True)
    args = parser.parse_args()
    try:
        checkpoint = args.checkpoint.expanduser().resolve()
        config = load_run_config(checkpoint)
        perturbations = perturbation_config(args, config.get("perturbations"))
        moving_goal = config["interface"].get("reference_mode") == "trajectory"
        if args.goal_period_s is not None and not moving_goal:
            raise ValueError("Goal-period override requires a moving-trajectory checkpoint.")
        if not 1 <= args.port <= 65535 or not 1 <= args.fps <= 60:
            raise ValueError("Port must be 1..65535 and scene FPS must be 1..60.")
        if not math.isfinite(args.speed) or not 0.1 <= args.speed <= 4.0 or args.max_steps < 0:
            raise ValueError("Playback speed must be 0.1..4.0 and max steps must be nonnegative.")
        if args.episode_length_s is not None and (
            not math.isfinite(args.episode_length_s) or args.episode_length_s <= 0
        ):
            raise ValueError("Episode length must be positive and finite.")
    except (ValueError, OSError) as error:
        parser.error(str(error))

    return args, checkpoint, config, perturbations


def main() -> None:
    """Start Isaac Lab and route browser controls through the simulation thread."""
    args, checkpoint, config, perturbations = parse_play_args()
    moving_goal = config["interface"].get("reference_mode") == "trajectory"
    launcher = AppLauncher(args)
    env = None
    server = None
    try:
        import torch
        from rsl_rl.runners import OnPolicyRunner

        from ambench_learn.eval.viser_scene import ViserScene
        from ambench_learn.policies.ppo.runtime import PPOVecEnv, make_env

        seed = config["seed"] if args.seed is None else args.seed
        env = PPOVecEnv(
            make_env(
                num_envs=1,
                device=args.device,
                seed=seed,
                episode_length_s=args.episode_length_s or config["episode_length_s"],
                embodiment=config["interface"]["embodiment"],
                scenario=config["interface"].get("scenario", "press_button"),
                crash_rules=config.get("crash_rules"),
                policy_body_rate_actions=config["interface"].get("policy_body_rate_actions", True),
                requested_history=config["interface"].get("requested_history", False),
                smoothness_source=config["interface"].get("smoothness_source", "applied"),
                attitude_controller=config["interface"].get("attitude_controller", "pd"),
                reference_mode=config["interface"].get("reference_mode", "stationary"),
                reference_period_s=config.get("evaluation_goal_period_s", 6.0),
                **perturbations,
            )
        )
        task = env.unwrapped
        if args.goal_period_s is not None:
            task.cfg.reference_period_s = args.goal_period_s
        runner = OnPolicyRunner(env, copy.deepcopy(config["runner_cfg"]), device=args.device)
        runner.load(str(checkpoint), load_optimizer=False, map_location=args.device)
        policy = runner.get_inference_policy(device=args.device)
        observations, _ = env.reset()
        server = viser.ViserServer(host=args.host, port=args.port, label="AM-Bench · PPO playback")
        # Keep the default share-button setting: toggling it off triggers a
        # conditional React hook bug in the supported Viser 0.2.23 frontend.
        server.gui.configure_theme(dark_mode=True, control_width="large")
        scene = ViserScene(server, task)
        commands: queue.Queue[tuple[str, object]] = queue.Queue()

        @server.on_client_connect
        def on_connect(client: viser.ClientHandle) -> None:
            client.camera.position = (-2.0, -3.0, 2.4)
            client.camera.look_at = (0.85, 0.0, 0.9)
            client.camera.up_direction = (0.0, 0.0, 1.0)

        task_label = (
            "Wipe pose control" if config["interface"].get("scenario") == "wipe_window_tracking" else "Press Button"
        )
        server.gui.add_markdown(
            f"## {task_label} · PPO\nGreen: EE-link goal · orange: configured tool point · blue: EE trail."
        )
        with server.gui.add_folder("Playback"):
            running_gui = server.gui.add_checkbox("Run", initial_value=args.autoplay)
            speed_gui = server.gui.add_slider("Speed", min=0.1, max=4.0, step=0.1, initial_value=args.speed)
            if moving_goal:
                goal_period_gui = server.gui.add_slider(
                    "Goal cycle (s)",
                    min=3.0,
                    max=30.0,
                    step=0.5,
                    initial_value=task.cfg.reference_period_s,
                )
                goal_period_gui.on_update(lambda event: commands.put(("goal_period", float(event.target.value))))
                server.gui.add_markdown(
                    f"Longer goal cycle = slower wiping. Checkpoint cycle: **{task.cfg.reference_period_s:g} s**."
                )
            step_gui = server.gui.add_button("Step frame")
            loop_gui = server.gui.add_checkbox("Continue after episode", initial_value=args.loop)
            noise_gui = server.gui.add_checkbox("Sample training noise", initial_value=False)
            seed_gui = server.gui.add_number("Seed", initial_value=seed, min=0, step=1)
            reset_gui = server.gui.add_button("Reset same seed")
            new_gui = server.gui.add_button("New seed")
        with server.gui.add_folder("Checkpoint", expand_by_default=False):
            choices = sorted({path.name for path in checkpoint.parent.glob("model_*.pt")} | {checkpoint.name})
            checkpoint_gui = server.gui.add_dropdown("Weights", options=choices, initial_value=checkpoint.name)
            load_gui = server.gui.add_button("Load checkpoint")
            checkpoint_status = server.gui.add_markdown(f"Loaded **{checkpoint.name}**")
        with server.gui.add_folder("Scene", expand_by_default=False):
            workspace_gui = server.gui.add_checkbox("Show workspace bounds", initial_value=True)
            trail_gui = server.gui.add_checkbox("Show EE trail", initial_value=True)
            camera_gui = server.gui.add_button("Reset camera")
        with server.gui.add_folder("Manual push", expand_by_default=False):
            push_gui = server.gui.add_slider("Velocity kick (m/s)", min=0.1, max=1.0, step=0.1, initial_value=0.3)
            for label, direction in (
                ("Push +X", (1, 0, 0)),
                ("Push -X", (-1, 0, 0)),
                ("Push +Y", (0, 1, 0)),
                ("Push -Y", (0, -1, 0)),
            ):
                button = server.gui.add_button(label)
                button.on_click(
                    lambda _, direction=direction: commands.put(("push", (direction, float(push_gui.value))))
                )
        status_gui = server.gui.add_markdown("Ready — press **Run**.")
        metrics_gui = server.gui.add_markdown("")
        with server.gui.add_folder("Reward breakdown", expand_by_default=False):
            rewards_gui = server.gui.add_markdown("Step the policy to see weighted reward contributions.")
        with server.gui.add_folder("Policy commands", expand_by_default=False):
            actions_gui = server.gui.add_markdown("Step the policy to see requested and applied commands.")
        running_gui.on_update(
            lambda event: commands.put(("run", bool(event.target.value))) if event.client is not None else None
        )
        step_gui.on_click(lambda _: commands.put(("step", None)))
        reset_gui.on_click(lambda _: commands.put(("reset", int(seed_gui.value))))
        new_gui.on_click(lambda _: commands.put(("reset", int(seed_gui.value) + 1)))
        load_gui.on_click(lambda _: commands.put(("load", checkpoint.parent / checkpoint_gui.value)))
        camera_gui.on_click(lambda _: commands.put(("camera", None)))

        running = args.autoplay
        pending_steps = 0
        total_steps = 0
        episode_steps = 0
        episode_return = 0.0
        completed = successes = 0
        last_reward = 0.0
        last_metrics = {}
        raw_actions = None
        last_frame = 0.0
        deadline = time.perf_counter()
        print(
            f"VISER_READY http://{args.host}:{server.get_port()} · {checkpoint} · "
            f"{scene.mesh_count} visual meshes / {scene.vertex_count} vertices",
            flush=True,
        )
        with torch.inference_mode():
            while launcher.app.is_running() and (not args.max_steps or total_steps < args.max_steps):
                while not commands.empty():
                    command, value = commands.get_nowait()
                    if command == "run":
                        running = value
                        status_gui.content = "Playing." if running else "Paused."
                        deadline = time.perf_counter()
                    elif command == "goal_period":
                        new_period = float(value)
                        task.set_reference_period(new_period)
                        observations = env.get_observations()
                        status_gui.content = f"Goal cycle: **{new_period:g} s**."
                    elif command == "step":
                        running = running_gui.value = False
                        pending_steps += max(1, round(1 / (task.step_dt * args.fps)))
                        status_gui.content = "Stepping one viewer frame."
                    elif command == "reset":
                        seed_gui.value = int(value)
                        env.seed(int(value))
                        observations, _ = env.reset()
                        scene.reset_trail()
                        actions_gui.content = "Applied command history has reset."
                        episode_steps = 0
                        episode_return = last_reward = 0.0
                        last_metrics = {}
                        raw_actions = None
                        pending_steps = 0
                        last_frame = 0.0
                        status_gui.content = f"Reset with seed **{value}**."
                        deadline = time.perf_counter()
                    elif command == "load":
                        # Candidate files are from this run; still validate the
                        # interface before loading weights on the simulator thread.
                        try:
                            candidate = load_run_config(value)
                            if candidate["runner_cfg"] != config["runner_cfg"]:
                                raise ValueError("Checkpoint architecture/settings differ from the running policy.")
                            runner.load(str(value), load_optimizer=False, map_location=args.device)
                            if moving_goal:
                                period = candidate.get("evaluation_goal_period_s", 6.0)
                                task.set_reference_period(period)
                                goal_period_gui.value = period
                        except (ValueError, OSError, RuntimeError) as error:
                            checkpoint_status.content = f"Load failed: {error}"
                            continue
                        checkpoint_status.content = f"Loaded **{value.name}**"
                        env.seed(int(seed_gui.value))
                        observations, _ = env.reset()
                        scene.reset_trail()
                        episode_steps = 0
                        episode_return = last_reward = 0.0
                        last_metrics = {}
                        raw_actions = None
                        pending_steps = 0
                        last_frame = 0.0
                        deadline = time.perf_counter()
                    elif command == "camera":
                        for client in server.get_clients().values():
                            on_connect(client)
                    elif command == "push":
                        direction, magnitude = value
                        velocity = task.robot.data.root_vel_w.clone()
                        velocity[:, :3] += velocity.new_tensor(direction) * magnitude
                        task.robot.write_root_velocity_to_sim(velocity)
                        observations = env.get_observations()
                        status_gui.content = f"Applied a **{magnitude:.1f} m/s** velocity kick."
                stepped = running or pending_steps > 0
                if stepped:
                    raw_actions = runner.alg.policy.act(observations) if noise_gui.value else policy(observations)
                    observations, reward, done, extras = env.step(raw_actions)
                    last_reward = reward[0].item()
                    episode_return += last_reward
                    episode_steps += 1
                    total_steps += 1
                    pending_steps = max(0, pending_steps - 1)
                    last_metrics = {key: val.item() for key, val in extras["log"].items()}
                    if done[0].item():
                        completed += 1
                        successes += int(extras["success"][0].item())
                        reason = termination_reason(extras)
                        status_gui.content = (
                            f"**{reason}** after {episode_steps * task.step_dt:.2f} s · "
                            f"return **{episode_return:.2f}**. Environment has reset."
                        )
                        print(
                            f"EPISODE_END reason={reason} steps={episode_steps} return={episode_return:.4f}", flush=True
                        )
                        scene.reset_trail()
                        raw_actions = None
                        actions_gui.content = "Episode ended; applied command history has reset."
                        episode_steps = 0
                        episode_return = 0.0
                        if not loop_gui.value:
                            running = running_gui.value = False
                            pending_steps = 0
                        last_frame = 0.0
                now = time.perf_counter()
                if now - last_frame >= 1 / args.fps:
                    distance = scene.update(append_trail=stepped)
                    scene.workspace.visible = workspace_gui.value
                    scene.trail.visible = trail_gui.value
                    metrics_gui.content = (
                        "| Metric | Value |\n|---|---:|\n"
                        f"| Episode time | {episode_steps * task.step_dt:.2f} s |\n"
                        f"| EE-link goal distance | {distance:.3f} m |\n"
                        f"| Step reward | {last_reward:.5f} |\n"
                        f"| Episode return | {episode_return:.2f} |\n"
                        f"| Rotor saturation | {last_metrics.get('Control/rotor_saturation_fraction', 0):.1%} |\n"
                        f"| Completed / successes | {completed} / {successes} |"
                    )
                    if last_metrics:
                        rewards_gui.content = "| Term | Per-step contribution |\n|---|---:|\n" + "\n".join(
                            f"| {key.removeprefix('Reward/')} | {val:.6f} |"
                            for key, val in last_metrics.items()
                            if key.startswith("Reward/")
                        )
                    if raw_actions is not None:
                        requested = raw_actions[0].cpu().tolist()
                        applied = (
                            getattr(task, "applied_commands", task.control_pipeline.applied_actions)[0].cpu().tolist()
                            if env.whole_body
                            else None
                        )
                        actions_gui.content = (
                            "| Index | Raw policy output | Applied normalized command |\n|---|---:|---:|\n"
                            + "\n".join(
                                (
                                    f"| {i} | {val:.3f} | {applied[i]:.3f} |"
                                    if applied is not None
                                    else f"| {i} | {val:.3f} | EE position increment |"
                                )
                                for i, val in enumerate(requested)
                            )
                        )
                    last_frame = now
                if stepped and running:
                    deadline = max(deadline + task.step_dt / speed_gui.value, now)
                    time.sleep(max(0.0, deadline - time.perf_counter()))
                else:
                    time.sleep(0.01 if not pending_steps else 0.0)
        print(f"VISER_PLAYBACK_FINISHED steps={total_steps} episodes={completed} successes={successes}", flush=True)
    except KeyboardInterrupt:
        print("Viser playback stopped.", flush=True)
    except BaseException:
        traceback.print_exc()
        launcher.app.app.post_quit(1)
        raise
    finally:
        if server is not None:
            server.stop()
        if env is not None:
            env.close()
        launcher.app.close()


if __name__ == "__main__":
    main()
