# Wipe tracking workflow

This experimental task develops aerial EE control in free space. It provides
stationary reaching and continuous figure-eight tracking, with an optional
30 s to 15 s speed curriculum. It does not attach a sponge, apply contact force,
or remove stains. The goal stays 0.6 m in front of the window. The upstream
contact-wiping benchmark remains a separate environment.

See [RL_DESIGN.md](../../../../../RL_DESIGN.md) for exact observation slices,
control frames, rewards and termination rules, and [EXPERIMENTS.md](EXPERIMENTS.md)
for measured local results. There are no pretrained checkpoints in this fork.

## Reference

For phase `a`, the window-local position is
`(-0.6, 0.15 sin(a), 0.10 sin(2a))` m. Each environment samples a reset phase;
window X/Y offsets vary by ±0.05 m. The goal orientation uses the robot's
authored window-to-EE frame conversion. The quad base starts at `(1, 0, 1.3)` m.

| Mode | Behavior |
| --- | --- |
| `--reference-mode stationary` | One goal point held for the entire episode |
| `--reference-mode trajectory` | A continuously moving target; default period 6 s |
| `--goal-period-curriculum 30 15` | Moving-target period decreases linearly over training iterations |

Changing reference mode requires a new stage initialized with
`--init-checkpoint`, or training from scratch. `--resume` is for an unchanged task.

The actor receives the current goal pose without explicit goal velocity or
phase. With requested history, actor/critic widths are 65/74; the critic's nine
extra values describe the window plane. Standard actions are world acceleration,
body-rate feedforward, bounded yaw and four arm targets (11 outputs). INDI is an
explicit option, while geometric PD remains the CLI default.

## 1. Stationary reaching

Run from the repository root in the activated Isaac Lab environment:

```bash
python -m ambench_learn.policies.ppo.train \
  --task wipe_window_tracking --embodiment ua_quad \
  --attitude-controller indi --reference-mode stationary \
  --requested-history --smoothness-source applied \
  --num-envs 4096 --iterations 3000 --rollout-steps 24 \
  --episode-length-s 20 --hidden-dims 512 256 128 \
  --learning-rate 0.0001 --lr-schedule fixed --gamma 0.999 --seed 0 \
  --headless --device cuda:0 --output-dir outputs/ppo/reach_indi
```

Choose a checkpoint using matched deterministic full-episode evaluations rather
than reward alone. The local experiment selected iteration 2250 for minimum
mean error; this is an observed result for that run, not a universal selection
rule. Its remaining error was about 10 cm, so it was not a solved reaching policy.

## 2. Moving-trajectory curriculum

A 30 s cycle moves at one fifth of the original six-second speed; a 15 s cycle
moves at two fifths. The schedule changes global training difficulty at PPO
rollout boundaries while preserving instantaneous target position. Episodes in
progress inherit the new speed. Resetting an episode randomizes its phase while
retaining the current training period.

For 3,000 iterations:

| Iteration | Goal period |
| --- | --- |
| 0 | 30 s |
| About 1500 | 22.5 s |
| 2999 | 15 s |

The episode horizon remains 20 s. Early episodes therefore cover part of a
30 s cycle, and later episodes exceed one 15 s cycle. Curriculum progress does
not depend on reward or success. There is no new reward shaping or observation
field for this stage.

Example detached run, assuming the stationary checkpoint above exists:

```bash
source .venv/bin/activate
export JAX_PLATFORMS=cpu

RUN_DIR="outputs/ppo/wipe_curriculum_$(date +%Y%m%d_%H%M%S)"
mkdir -p outputs/ppo

nohup env CUDA_VISIBLE_DEVICES=0 \
  python -u -m ambench_learn.policies.ppo.train \
  --task wipe_window_tracking --embodiment ua_quad \
  --attitude-controller indi --reference-mode trajectory \
  --goal-period-curriculum 30 15 \
  --init-checkpoint outputs/ppo/reach_indi/model_2250.pt \
  --requested-history --smoothness-source applied \
  --num-envs 4096 --iterations 3000 --rollout-steps 24 \
  --episode-length-s 20 --hidden-dims 512 256 128 \
  --learning-rate 0.0001 --lr-schedule fixed --gamma 0.999 --seed 0 \
  --headless --device cuda:0 --output-dir "$RUN_DIR" \
  > "${RUN_DIR}.log" 2>&1 &

echo "PID: $!"
tail -f "${RUN_DIR}.log"
```

Use your selected checkpoint path. `--init-checkpoint` transfers compatible
weights and normalization with a fresh optimizer and iteration clock. Omit it
to train from scratch. Ensure the previous GPU-heavy job has ended before
launching another. Choose a smaller environment count if GPU capacity requires it.

The curriculum logs `Curriculum/goal_period_s` and `Curriculum/progress` in
CLI/TensorBoard. It is saved in the versioned interface inside `run.json`;
checkpoint evaluation and playback recover the period from the saved iteration.
To train the original fixed six-second trajectory, omit the curriculum flag.

## 3. Resume the same curriculum

```bash
python -m ambench_learn.policies.ppo.train \
  --task wipe_window_tracking --embodiment ua_quad \
  --attitude-controller indi --reference-mode trajectory \
  --requested-history --smoothness-source applied \
  --num-envs 4096 --iterations 1000 --rollout-steps 24 \
  --episode-length-s 20 --hidden-dims 512 256 128 \
  --learning-rate 0.0001 --lr-schedule fixed --gamma 0.999 --seed 0 \
  --resume outputs/ppo/<curriculum-run>/model_final.pt \
  --headless --device cuda:0 --output-dir outputs/ppo/wipe_curriculum_resumed
```

`--iterations 1000` means 1,000 additional updates. Resume restores policy,
critic, normalization, optimizer and absolute iteration count. The original
schedule is read automatically; it does not restart at 30 s or stretch to the
new total budget. Once its original end is reached, the period stays at 15 s.
Physics/controller state resets. Preserve the original run and choose a new
empty output directory.

## 4. Evaluate and inspect

```bash
python -m ambench_learn.policies.ppo.eval \
  --checkpoint outputs/ppo/<run>/model_final.pt \
  --num-rollouts 16 --seed 42 \
  --headless --device cuda:0 --output-dir outputs/eval/ppo/<evaluation>
```

Use matching seeds and horizons across checkpoints. Success requires 80% of
samples within 5 cm and 0.3 rad over an episode lasting at least six seconds.
A high return can still reflect stable flight with poor path tracking; inspect
position error, tolerance coverage, crashes, saturation and action clipping.

For browser inspection:

```bash
python -m ambench_learn.policies.ppo.play \
  --checkpoint outputs/ppo/<run>/model_final.pt \
  --headless --device cpu --host 127.0.0.1 --port 8081 \
  --fps 15 --seed 42 --autoplay --loop
```

Forward `18081:127.0.0.1:8081` using SSH from your local machine, then open
`http://localhost:18081`. See the [PPO README](README.md#browser-playback-over-ssh)
for the full tunnel command and controls.

**Goal cycle (s)** changes reference speed live, preserving position and the
selected period across episode resets. `--goal-period-s 30` starts slowly;
loading another checkpoint restores its saved period. **Speed** scales playback
of the whole simulator instead. These are inspection overrides, not changes to
saved training metadata. A stationary checkpoint still plays a stationary goal.

## Remaining limitations

- The moving-target actor lacks reference velocity/phase inputs for anticipation.
- Dense rewards and applied-command regularization can favor stable offsets.
- Local policies showed high clipping/saturation and low tolerance coverage.
- Window reset uses a generic root-state event that can emit CPU PhysX warnings
  about velocity writes to a kinematic body; pose reset still proceeds.
- Full contact wiping needs separate sponge/contact/force/stain logic and validation.
