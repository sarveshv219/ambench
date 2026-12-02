# State-based PPO in this fork

This fork adds experimental RSL-RL PPO for the UAQuad aerial manipulator and a
floating end-effector oracle. The wipe scenario supports stationary reaching,
moving free-space figure-eight goals, and a linear goal-speed curriculum.
Training, deterministic evaluation and Viser playback share saved interfaces.

This is experimental control work. The moving goal remains **0.6 m in front of
the window**; the task does not hold a sponge, contact the glass or remove
stains. It does not establish completion of the upstream Wipe Window benchmark.

- [Current MDP, frames and design choices](../../../../../RL_DESIGN.md)
- [Wipe training and curriculum commands](WIPE_TRACKING.md)
- [Measured local results and limitations](EXPERIMENTS.md)

## Installation

Use an activated Python 3.11 environment with Isaac Sim 5.1 and Isaac Lab
installed. This checkout used `.venv`; the upstream setup also supports the
sibling `../IsaacLab/env_isaaclab` environment. Creating a bare virtual
environment alone does not install Isaac Sim or Isaac Lab.

From the repository root, after the main AM-Bench installation:

```bash
source .venv/bin/activate
uv pip install -e 'source/ambench_learn[ppo-viewer]'
export JAX_PLATFORMS=cpu
export ACADOS_SOURCE_DIR="$(pwd)/ext/acados"
export LD_LIBRARY_PATH="$ACADOS_SOURCE_DIR/lib:$ACADOS_SOURCE_DIR/build:$LD_LIBRARY_PATH"
```

Use `[ppo]` instead of `[ppo-viewer]` if browser playback is unnecessary.
`isaaclab_rl` must be available from the Isaac Lab installation. Tested local
versions include PyTorch 2.7.0, RSL-RL 3.1.2 and Viser 0.2.23. The package extra
pins RSL-RL because the adapter depends on its runner/checkpoint API.

## Entrypoints

| Command | Purpose |
| --- | --- |
| `python -m ambench_learn.policies.ppo.train` | Fresh training, weight initialization or optimizer-preserving resume |
| `python -m ambench_learn.policies.ppo.eval` | Formal rollouts and reports; deterministic unless `--stochastic` |
| `python -m ambench_learn.policies.ppo.play` | Interactive browser viewer using Isaac Lab physics |

Run each with `--help` for the full interface. Commands below run from the repo
root in the activated environment. Training output directories must be empty.

## Bounded smoke run

```bash
python -m ambench_learn.policies.ppo.train \
  --task wipe_window_tracking --embodiment ua_quad \
  --attitude-controller indi --reference-mode trajectory \
  --goal-period-curriculum 30 15 --requested-history \
  --num-envs 4 --iterations 2 --rollout-steps 24 \
  --episode-length-s 0.2 --headless --device cuda:0 \
  --output-dir outputs/ppo/wipe_curriculum_smoke
```

This checks startup, finite updates and saving, not learning or full-episode
success. Use [the wiping workflow](WIPE_TRACKING.md) for full training commands,
including initialization, resume and a detached `nohup` launch.

## Evaluation

Keep the checkpoint and its `run.json` together:

```bash
python -m ambench_learn.policies.ppo.eval \
  --checkpoint outputs/ppo/<run>/model_final.pt \
  --num-rollouts 16 --seed 42 \
  --headless --device cuda:0 \
  --output-dir outputs/eval/ppo/<evaluation>
```

Evaluation restores the saved task, controller, observation/action layout,
reference mode, curriculum period, crash rules and perturbations. It uses one
environment and the saved episode duration by default. Compare checkpoints on
the same seeds and full horizons. Add `--stochastic` only for a separate noisy
comparison. `--save-video` requires the configured cameras and more GPU memory.
Generated reports include returns, position errors and specific terminal
outcomes. The viewer is for inspection and does not replace these reports.

## Browser playback over SSH

Start playback on the simulation server:

```bash
python -m ambench_learn.policies.ppo.play \
  --checkpoint outputs/ppo/<run>/model_final.pt \
  --headless --device cpu --host 127.0.0.1 --port 8081 \
  --fps 15 --seed 42 --autoplay --loop
```

On your local machine:

```bash
ssh -N -L 18081:127.0.0.1:8081 <user>@<server>
```

Open **http://localhost:18081**. The SSH tunnel must run locally and the playback
process must remain active on the server. A tunnel alone does not start the
viewer. If another process occupies the local port, choose another local port;
SSH server forwarding restrictions require server configuration changes.

The green dot is the EE-link target, the orange marker is the configured tool
point, and the blue trace is the EE path. The goal-error segment connects EE and
target. Controls include run/pause, frame stepping, episode reset, checkpoint
selection, action noise and manual velocity kicks. Workspace bounds and
primitive colors are displayed; textures and propeller animation are not copied.

For trajectory checkpoints, **Goal cycle (s)** changes the goal period live
between 3 and 30 simulated seconds without a position jump. A longer period
means slower wiping. Add `--goal-period-s 30` to start slowly. The chosen period
persists across episode resets; loading another checkpoint restores that
checkpoint's period. **Speed** changes wall-clock pacing of the whole simulation,
not relative goal speed. CPU physics may be slower than the requested playback
rate. Omit `--loop` to pause after one episode; use `--max-steps` for a bounded run.

On a single GPU, run one heavy Isaac workload at a time. A lightweight CPU
playback instance was used alongside training, but it still initializes Kit and
uses some graphics memory. Check capacity before starting it.

## Other supported experiments

`--task press_button` constructs the earlier RL specialization; it is the CLI
default, so pass `--task wipe_window_tracking` explicitly for wiping. UAQuad is
the default embodiment. `--embodiment ee` selects the floating EE oracle.
`--no-body-rate-actions` retains the eight-action ablation; it is not compatible
with an 11-action checkpoint. Requested history and requested-command smoothness
are explicit wipe-UAQuad options. Existing benchmark registry entries are not
replaced with PPO environments.

## Validation

```bash
python -m pytest source/ambench_learn/tests/policies/ppo -q
pre-commit run --all-files
```

Isaac-dependent tests are opt-in. Run them when the GPU is free:

```bash
AMBENCH_RUN_SIM_TESTS=1 python -m pytest source/ambench_learn/tests/policies/ppo -q
```

The targeted curriculum test also supports lightweight CPU physics:

```bash
AMBENCH_RUN_SIM_TESTS=1 AMBENCH_SIM_TEST_DEVICE=cpu \
  python -m pytest source/ambench_learn/tests/policies/ppo/test_goal_period_curriculum_sim.py -q
```

Tests and smoke runs do not establish policy convergence. Weights, videos,
TensorBoard files and local experiment artifacts remain ignored by Git; users
must train locally or separately obtain a checkpoint with matching metadata.
