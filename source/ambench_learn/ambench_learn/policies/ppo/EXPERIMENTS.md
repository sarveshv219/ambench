# Local RL experiment notes

These measurements describe development runs, not published benchmark scores or
a released task-solving policy. Raw logs, checkpoints, sweep traces and plots
were generated under ignored `outputs/` directories and are not shipped. The
source includes functional tests; it does not package every exploratory launcher.

## INDI versus the current PD controller

The low-level comparison held the base feedback controller, reference commands,
outer attitude gains, robot and allocator fixed. Eight cases used four signed
replicas per controller, followed by nominal-inertia factors 0.7 and 1.3. Across
192 eight-second trajectories, all survived and no rotor saturation occurred.

| Nominal-model case | PD base-position RMSE | INDI base-position RMSE |
| --- | --- | --- |
| Fixed-arm hover | 0.11 cm | 0.11 cm |
| Moving arm | 6.84 cm | 1.32 cm |
| External torque step | 16.43 cm | 0.19 cm |
| Moving arm plus torque | 17.83 cm | 1.33 cm |

This supports better rejection of the tested arm motion and torque disturbances
than the current PD tuning. It does not measure learned EE accuracy, establish
robustness to all saturation/rotor-lag regimes, or compare against a separately
optimized PD controller. The fixed-effectiveness torque-space INDI prototype is
not an exact implementation of the reference paper. Both controllers retained
an offset when policy-like acceleration and body-rate references cancelled.

## Stationary-goal INDI checkpoint sweep

A matched deterministic sweep evaluated 31 checkpoints from indices 2000 through
3450, on the same 16 randomized stationary goals for 20 s each. All 496 episodes
survived, but none met the complete position/orientation tracking success rule.
Parallel groups matched reset targets and observations within numerical tolerance;
batched actor outputs were checked against native RSL-RL inference.

| Checkpoint | Mean EE error | Final-five-second EE error |
| --- | --- | --- |
| 2000 | 12.8 cm | 11.4 cm |
| 2250 | **10.3 cm** | **9.7 cm** |
| 2500 | 10.6 cm | 9.9 cm |
| 2600 | 11.1 cm | 10.2 cm |
| Original final (index 2999) | 13.6 cm | 13.2 cm |
| Continuation 3450 | 13.8 cm | 13.1 cm |

Index 2250 had minimum mean error on this batch and was selected as the initial
policy for subsequent trajectory stages. At 2500/2600, position-only time within
5 cm was about 6.7%, versus about 2% at 2250; minimum mean error is not the same
as maximum tolerance coverage. This is one fixed goal batch, not independent
multi-seed confirmation. Continued stationary training did not improve accuracy.

## Fixed-six-second trajectory stage

Fine-tuning stationary checkpoint 2250 on moving figure-eight goals reduced
training mean error from approximately 19 cm initially to 9.5–10 cm later.
Around iteration 2565, the latest 50-iteration mean was 10.1 cm and the latest
completed batch contained 4096 full-length episodes, no crashes and no successes.
Action clipping was approximately 79%, rotor saturation 47%, and tracked
fraction only about 3%. These are noisy training statistics, not deterministic
evaluation results. The run was stopped; the latest saved checkpoint was 2600.

## Goal-period curriculum

The next stage decreases the moving-goal cycle from 30 s to 15 s over the
training iteration budget, initialized from stationary checkpoint 2250. It
keeps the existing rewards, observations, control limits and PPO settings.

Validation covered schedule endpoints, midpoint, clamping, checkpoint period
restoration, absolute resume timing, phase continuity, rollout-boundary updates
and isolated resets. Bounded fresh/resumed CLI runs also passed. Those checks
verify implementation, not improved learning; curriculum convergence and contact
wiping success are not established here.

## Other retained ablations and fixes

- Eight-action acceleration/yaw/arm control removed independent rate feedforward;
  the run showed frequent workspace exits and was stopped. The flag remains for
  reproducibility and uses a separate action/observation contract.
- Requested-history and requested-smoothness options distinguish policy requests
  from the applied slew-limited commands. The selected baseline keeps both
  histories but scores smoothness on applied commands.
- Pose-derived rate feedback addresses simulator angular-rate inconsistencies.
- Staging robot commands for one scene flush corrected a CPU-only upward launch
  caused by duplicate external-force submission. Matched GPU probes did not
  exhibit the same launch. This fix is separate from the residual tracking error.

See [the design](../../../../../RL_DESIGN.md) for exact implementation choices
and [the workflow](WIPE_TRACKING.md) for current commands. Compare new runs on
position/orientation quality and outcome rates, alongside reward and survival.
