# RL design in this fork

This fork adds experimental state-based PPO for the UAQuad aerial manipulator
and a floating end-effector (EE) oracle. The active development path is
free-space wipe-trajectory tracking with an optional 30 s to 15 s goal-period
curriculum. Surface-contact wiping and stain removal are not trained by this
specialization. The upstream registry retains its 12 benchmark task families.

- [Training, evaluation and playback](source/ambench_learn/ambench_learn/policies/ppo/README.md)
- [Wiping workflow and curriculum](source/ambench_learn/ambench_learn/policies/ppo/WIPE_TRACKING.md)
- [Local experiment results](source/ambench_learn/ambench_learn/policies/ppo/EXPERIMENTS.md)

## Embodiment and control

| Component | Configuration |
| --- | --- |
| Robot | Existing UAQuad: four rotors, four arm joints, closed gripper |
| Policy | PPO at 150 Hz; state observations; no images |
| Inner controller | 300 Hz geometric attitude PD, or explicit experimental torque-space INDI |
| Allocation | Existing rotor allocation and physical thrust limits; saturation enabled |
| Arm | Existing implicit joint actuators |
| IK | Bypassed for the acceleration/body-rate/joint policy |
| Initial base position | Wipe: `(1.0, 0.0, 1.3)` m; EE oracle: `(1.4, 0.0, 1.0)` m |

`--attitude-controller pd` is the default. `--attitude-controller indi` selects
`UA_QUAD_ACCELERATION_INDI_POSE_RATES` for wipe tracking. Controller selection is
part of the saved checkpoint contract; loading PD weights does not silently
switch them to INDI. Both wipe profiles share pose-derived body angular rates
and joint velocities, timestamped at physics time and cleared on reset.
Simulator-derived base linear velocity is retained.

INDI uses fixed nominal inertia, matched 20 Hz filters for measured angular
acceleration and previously allocated torque, and incremental torque feedback.
It retains the PD outer attitude reference with gains 16/6 and body-thrust COM
compensation. This is a simplified torque-space implementation, without online
effectiveness estimation, a rotor-speed feedback model, or translational INDI.
Aerodynamic-effects mode is not supported by this experimental controller;
external force/velocity disturbances are separate options.

`RobotIO.apply()` stages commands. Isaac Lab's scene writes them once per physics
step; a second immediate write previously doubled external forces on CPU
physics. The shared correction is covered by a CPU/GPU force-response test.

## Actions

The standard policy has 11 normalized outputs. The adapter clips them to
`[-1, 1]`, scales motion commands, and appends a fixed closed-gripper command.

| Channels | Meaning | Limits |
| --- | --- | --- |
| 0:3 | Gravity-free acceleration in world axes | ±`[4, 4, 3]` m/s² |
| 3:6 | Body-rate feedforward in body axes | ±1 rad/s |
| 6 | Absolute world yaw target | ±0.35 rad; 0.5 rad/s target slew |
| 7:11 | Absolute arm joint targets | Soft joint limits intersected with ±π/2; 1 rad/s target slew |

Yaw and arm slew limits apply every physics substep. Acceleration and body-rate
channels have amplitude limits, without the same slew filter. Applied history
means the commands after this limiter, not measured rotor thrust or arm tracking.
Body-rate feedforward can oppose acceleration-derived attitude feedback; INDI
does not remove that redundancy.

The retained `--no-body-rate-actions` ablation has eight outputs: acceleration
XYZ, yaw and four arm targets, with native body-rate feedforward fixed to zero.
It uses its own checkpoint contract and observation dimensions.

## Wipe observations

The 11-action UAQuad actor has 54 inputs, or **65 with `--requested-history`**.
The critic appends nine privileged values, giving **63 or 74** inputs.

| Actor slice | Field |
| --- | --- |
| 0:3 | Base linear velocity in body frame, m/s |
| 3:6 | Pose-derived body angular velocity, rad/s |
| 6:15 | Body-to-world rotation matrix, row-major |
| 15:19 | Normalized arm joint positions |
| 19:22 | Goal minus base position, in base frame |
| 22:25 | Goal minus EE-link position, in EE frame |
| 25:29 | Relative goal quaternion, WXYZ with nonnegative W |
| 29:33 | Pose-derived arm joint velocities, rad/s |
| 33:44 | Previous applied normalized command |
| 44:45 | Minimum base/EE height |
| 45:48 | Minimum base/EE clearance from lower workspace bounds |
| 48:51 | Minimum base/EE clearance from upper workspace bounds |
| 51:54 | Window normal in base frame |
| 54:65 | Optional previous clipped requested command, before limiting |

The critic's extra values are window position relative to the base (3), window
orientation relative to the base (4), and signed base/EE distances to the window
plane (2). They describe the infinite plane, not exact collision clearances.
The actor receives the current target pose, without reference velocity,
acceleration, phase or period as explicit inputs.

The floating EE diagnostic has 38 actor and 47 critic inputs. The eight-action
UAQuad ablation has 51/60 inputs, or 59/68 with requested history. Press Button
uses separate contracts: 55 UAQuad state inputs with button progress, or 21 EE
inputs, and does not use the wipe critic privileges.

## Reference and curriculum

Window-local path coordinates are
`(-0.6, 0.15 sin(a), 0.10 sin(2a))` m. Goal orientation follows the authored
window-to-EE frame conversion. Window X/Y offsets vary by ±0.05 m at reset.

- `--reference-mode stationary`: sample a phase and hold one goal per episode.
- `--reference-mode trajectory`: advance phase continuously; default cycle 6 s.
- `--goal-period-curriculum 30 15`: linearly shorten the moving-goal period
  from 30 s at iteration 0 to 15 s at the final requested iteration.

The curriculum updates at PPO rollout boundaries and adjusts phase to preserve
the current target position. It applies to episodes already in progress and
holds the final period after its timeline ends. A resumed run keeps the original
absolute iteration timeline. Evaluation/playback derive the period from each
checkpoint's saved iteration. Episodes default to 20 s; a 30 s cycle therefore
covers only part of the path in an early episode, with randomized starting phase.

## Rewards

For the standard UAQuad, let `d` be EE-link position error, `theta` the
sign-invariant quaternion orientation error, `u` the applied normalized command,
and `v` the command used for smoothness. By default `v = u`;
`--smoothness-source requested` instead uses clipped requests and requires
requested-history observations.

| Component | Reward rate |
| --- | --- |
| Position | `4 exp(-1.2 d)` |
| Orientation | `exp(-theta)` |
| Base smoothness | `0.5 exp(-sum((v[:7] - previous_v[:7])²))` |
| Joint smoothness | `exp(-sum(abs(v[7:] - previous_v[7:])))` |
| Base magnitude | `0.1 exp(-sum(u[:7]²))` |

All rates are multiplied by the policy timestep, **1/150 s**. A crash adds
**-20 once**, without timestep scaling. Wipe tracking has no button-progress
reward, stain reward or success bonus. The EE oracle receives the two pose
terms and crash cost. The eight-action variant uses channels 0:4 and 4:8 for
base and arm regularization.

The design adapts the pose/action formulation of
[Deshmukh et al., Global End-Effector Pose Control of an Underactuated Aerial Manipulator via Reinforcement Learning](https://arxiv.org/abs/2512.21085).
It is not an exact reproduction: morphology, controller details, normalized
command regularization, timestep integration, observation additions, safety
bounds and the wipe reference differ. Applied-command smoothness can become
nearly constant under tight slew limits; high reward is not proof of accurate
tracking. Judge distance, tolerance coverage and success separately.

## Terminations and disturbances

A crash occurs on robot/window or actual ground contact above 1 N, base tilt
beyond 60 degrees, or base/EE exit from the environment-local workspace
`[-0.5, -1.75, 0]` to `[2.6, 1.75, 2.0]` m. The optional EE-height guard is off;
there is no default 0.15 m clearance termination. Failure takes priority.

At the horizon, wipe success requires at least 80% of samples within **5 cm**
and **0.3 rad**, with at least six simulated seconds. This is a quality label,
not early termination or a bonus. Horizon endings are truncations for PPO
bootstrapping. Named outcomes are retained across automatic resets.

Wind and pushes default to zero. `--wind-force-max` specifies external force
bounds per world axis in N; `--push-velocity-max` specifies additive velocity
kicks in m/s. Interval flags set resampling times. These options do not simulate
wind speed or reproduce the full rotor aerodynamic-effects model.

Press Button has its own success signal and allows intended button contact.
Its quad reward also includes proximity-gated button displacement and +200
terminal success; the EE oracle retains its earlier distance/progress reward.

## PPO and checkpoint semantics

| Setting | Default |
| --- | --- |
| Actor and critic | Separate `[512, 256, 128]` ELU MLPs; observation normalization |
| Rollout | 24 steps per environment |
| Learning rate | Fixed `1e-4`; adaptive schedule optional |
| Discount / GAE | 0.999 / 0.95 |
| Epochs / minibatches | 4 / 4 |
| PPO clip / entropy coefficient | 0.2 / 0.005 |
| Initial action noise / gradient norm limit | 0.35 / 1.0 |

`--init-checkpoint` transfers weights and normalization to a compatible reference
stage, resetting optimizer and iteration count. `--resume` restores optimizer
state too and continues an unchanged task/configuration. `--iterations` counts
additional iterations on resume. Simulator state is reset, not checkpointed.
Keep `run.json` beside weights; the loader checks versioned task, controller,
action, observation and reference contracts. Fixed-period older contracts remain
supported with their original behavior.

CLI/TensorBoard report weighted reward terms, EE distance, orientation error,
clipping, slew limiting, rotor saturation, termination counts and completed
fractions. Curriculum runs also log period and progress. Mean episode
return/length appear after completions. In this RSL-RL version the displayed
clock-style ETA can wrap after 24 hours.

## Validation and limits

CPU checks cover command scaling, history, rates, INDI, logging, curriculum and
checkpoint contracts. Opt-in Isaac Lab tests cover physics stepping, resets,
forces, controller disturbances and curriculum timing. See the PPO README for
commands. The curriculum additionally passed bounded fresh/resumed CLI smoke
runs; full convergence is not established. No trained weights or generated
results are shipped in this fork. See the experiment notes for measured local
results, including the remaining tracking error and high actuator saturation.
